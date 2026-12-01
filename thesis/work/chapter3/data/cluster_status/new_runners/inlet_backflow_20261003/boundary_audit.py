def boundary_audit(ns, aux):
    """Permit inlet outflow, while keeping unsupported flow patterns explicit."""
    g, gin, gout = aux['G'], aux['Gin'], aux['Gout']
    gl, gr = (ns['A_L'] @ g.T).T, (ns['A_R'] @ g.T).T
    split_faces = ((gl < 0) | (gr < 0))[:, 1:-1]
    outlet_ok = bool((gout >= 0).all())
    density_ok = bool((aux['rho'] > 0).all())
    reasons = []
    if not outlet_ok:
        reasons.append('outlet_backflow_requires_reservoir_state')
    if not density_ok:
        reasons.append('nonpositive_density')
    scale = ns['K_FLOW']
    return dict(boundary_flow_supported=outlet_ok and density_ok,
                boundary_rejection_reasons=reasons,
                inlet_backflow=bool((gin < 0).any()),
                min_inlet_flow_kg_s=float(gin.min().detach())*scale,
                min_outlet_flow_kg_s=float(gout.min().detach())*scale,
                min_cell_flow_kg_s=float(g.min().detach())*scale,
                internal_signed_split_faces=int(split_faces.sum()),
                boundary_model='inlet_backflow_signed_donor_v2')
