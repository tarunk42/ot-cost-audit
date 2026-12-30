"""WPR functions copied verbatim from aailab-kaist/wpr @ da78884 (via x1b_wpr_epsilon/modal_x1b.py)."""


def symmetrize_and_selfloop(coo, self_val: float = 1.0):
    import torch
    """
    Given a sparse COO tensor of shape (L, L), add symmetric entries and self-loops.
    - For each (i,j,val), ensure (j,i,val) exists.
    - For each i, set (i,i) = self_val (override any existing).
    If duplicates occur, take the maximum value.
    """
    coo = coo.coalesce()
    idx = coo.indices()  # 2 x nnz
    vals = coo.values()  # nnz
    L = coo.size(0)

    # original entries
    i_idx, j_idx = idx[0], idx[1]
    v = vals

    # symmetric entries
    sym_i = torch.cat([i_idx, j_idx], dim=0)
    sym_j = torch.cat([j_idx, i_idx], dim=0)
    sym_v = torch.cat([v, v], dim=0)

    # self-loop entries
    self_idx = torch.arange(L, device=v.device)
    self_i = torch.cat([self_idx, ], dim=0)
    self_j = torch.cat([self_idx, ], dim=0)
    self_v = torch.full((L,), self_val, device=v.device)

    # combine all
    all_i = torch.cat([sym_i, self_i], dim=0)
    all_j = torch.cat([sym_j, self_j], dim=0)
    all_v = torch.cat([sym_v, self_v], dim=0)

    # unique (i,j) with max value
    coords = torch.stack([all_i, all_j], dim=1)  # (total, 2)
    unique_coords, inv = torch.unique(coords, dim=0, return_inverse=True)
    # reduce to max value per unique
    max_v = torch.zeros(unique_coords.size(0), device=v.device)
    max_v = max_v.scatter_reduce(0, inv, all_v, reduce='amax', include_self=True)

    new_idx = unique_coords.t()  # 2 x nnz_new
    return torch.sparse_coo_tensor(new_idx, max_v, (L, L), device=v.device)


def sparse_sinkhorn_sequence_topk(pi_r,  # (B,T,N)
                                  pi_theta,  # (B,T,N)
                                  K,  # (N,N)  sparse exp(-C/ε)
                                  start: int,
                                  ends,
                                  seq,  # (B,T)  label indices
                                  top_k: int = 128,
                                  epsilon: float = 0.01,
                                  max_iter: int = 10,
                                  tol: float = 1e-6,
                                  normalize=False):
    import torch
    B, T, N = pi_r.shape
    M = B * T
    device = pi_r.device

    pi_r_flat = pi_r.view(M, N)
    pi_theta_flat = pi_theta.view(M, N)

    active_list = [torch.arange(start, min(T, ends[b].item()), device=device) + b * T for b in range(B)]
    active_list = torch.cat(active_list, dim=0)
    active = torch.zeros(M, dtype=torch.bool, device=device)
    active[active_list] = True

    idx_r = torch.topk(pi_r_flat[active], top_k, dim=-1).indices  # (M,K)
    idx_t = torch.topk(pi_theta_flat[active], top_k, dim=-1).indices  # (M,K)
    idx_lab = seq[:, start:]

    support = torch.unique(torch.cat([idx_r.flatten(), idx_t.flatten(), idx_lab.flatten()], dim=-1))
    support, _ = torch.sort(support)  # (Ns,)
    support = torch.unique(torch.cat([support[support != 0], torch.tensor([1], device=support.device)]))
    Ns = support.numel()

    mapping = torch.full((N,), -1, dtype=torch.long, device=device)
    mapping[support] = torch.arange(Ns, device=device)  # support[i] -> i
    dust_idx = Ns

    pi_r_sub = pi_r_flat[:, support]  # (M,Ns)
    pi_t_sub = pi_theta_flat[:, support]

    tail_r = (1.0 - pi_r_sub.sum(-1, keepdim=True)).clamp_min(0.)  # (M,1)
    tail_t = (1.0 - pi_t_sub.sum(-1, keepdim=True)).clamp_min(0.)

    pi_r_sub = torch.cat([pi_r_sub, tail_r], dim=-1)  # (M,Ns+1)
    pi_t_sub = torch.cat([pi_t_sub, tail_t], dim=-1)

    Nsub = Ns + 1

    idx = K.indices()  # (2, nnz)
    val = K.values()

    keep = (mapping[idx[0]] >= 0) & (mapping[idx[1]] >= 0)
    row_new = mapping[idx[0, keep]]
    col_new = mapping[idx[1, keep]]
    val_new = val[keep]

    idx_dust = torch.tensor([[dust_idx], [dust_idx]], device=device)
    val_dust = torch.ones(1, device=device)

    K_sub = torch.sparse_coo_tensor(
        torch.cat([torch.stack([row_new, col_new]), idx_dust], dim=1),
        torch.cat([val_new, val_dust]),
        size=(Nsub, Nsub)
    ).coalesce()
    Kt_sub = K_sub.transpose(0, 1).coalesce()

    u = torch.ones(M, Nsub, device=device)
    v = torch.ones_like(u)

    active_list = [torch.arange(start, min(T, ends[b].item()), device=device) + b * T
                   for b in range(B)]
    active = torch.cat(active_list, dim=0)

    for _ in range(max_iter):
        if active.numel() == 0:
            break

        u_act = u[active]
        v_act = v[active]

        Kv = torch.sparse.mm(K_sub, v_act.t()).t()
        u_new = pi_t_sub[active] / (Kv + 1e-16)

        Ktu = torch.sparse.mm(Kt_sub, u_new.t()).t()
        v_new = pi_r_sub[active] / (Ktu + 1e-16)

        delta = (u_new - u_act).abs().max(dim=1).values
        u[active] = u_new
        v[active] = v_new

        active = active[delta > tol]

    seq_flat = seq.reshape(M)
    col_sub = mapping[seq_flat]  # (M,)
    col_sub = torch.where(col_sub < 0, col_sub.new_full((), dust_idx), col_sub)

    if normalize:
        u_max, _ = torch.max(u, dim=1, keepdim=True)
        u_scale = u / torch.where(u_max == 0, torch.ones_like(u_max), u_max)
        tiny = torch.finfo(torch.float32).tiny
        u_scale = torch.clamp(u_scale, min=tiny)
        f_sub = epsilon * torch.log(u_scale)
        f_sub = f_sub - f_sub.mean(dim=1, keepdim=True)
    else:
        f_sub = epsilon * torch.log(u + 1e-16)  # (M,Nsub)
    f_lab = f_sub[torch.arange(M, device=device), col_sub]  # (M,)
    f_labels = f_lab.view(B, T)

    return f_labels
