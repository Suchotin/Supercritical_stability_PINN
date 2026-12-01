def transport_face_fluxes(g, h, gin, h_in, central, left, right, upwind):
    """Conservative signed donor split at faces touching reverse flow.

    At nonnegative donors retain the exact legacy operation order. At a
    reverse/mixed face, mass flux is G_L^+ + G_R^- and enthalpy flux is
    (G h)_L^+ + (G h)_R^-. These are shared face fluxes, not extra sources.
    The split is continuous at G=0 and agrees with the one-sided donor for
    uniform-sign flow. Intended for the existing P_CONV=0 donor matrices.
    """
    gc = (central @ g.T).T
    if upwind:
        gl, gr = (left @ g.T).T, (right @ g.T).T
        legacy_g = torch.where(gc >= 0, gl, gr)
        legacy_h = torch.where(gc >= 0, (left @ (g*h).T).T, (right @ (g*h).T).T)
        gp, gm = g.clamp_min(0), g.clamp_max(0)
        split_g = (left @ gp.T).T + (right @ gm.T).T
        split_h = (left @ (gp*h).T).T + (right @ (gm*h).T).T
        reverse_donor = (gl < 0) | (gr < 0)
        gf = torch.where(reverse_donor, split_g, legacy_g)
        gh = torch.where(reverse_donor, split_h, legacy_h)
    else:
        gf, gh = gc, (central @ (g*h).T).T
    gin = gin.reshape(-1, 1)
    gh_in = torch.where(gin >= 0, gin*h_in, gin*h[:, :1])
    return torch.cat([gin, gf[:, 1:]], 1), torch.cat([gh_in, gh[:, 1:]], 1)
