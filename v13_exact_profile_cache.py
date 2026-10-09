"""Exact cache update for frozen neural prefixes; does not change the solution.

Install before loading/resuming a run. Coordinate gradients bypass this cache.
"""
import copy
import torch


def install_exact_profile_cache(profile_class):
    if getattr(profile_class,'_incremental_cache_installed',False):
        return
    original_forward=profile_class.forward

    def advance(self,z,value,net,factor):
        context=None
        if self.ns is not None:
            hh=self.ns['h_in']+self.ns['case_fv'].nspc*value[:,1:]
            rho,chi=self.ns['rho_chi'](hh)
            context=torch.cat([value[:,1:],rho/2,chi/2],1)
        delta=net(z,torch.ones_like(z),context)
        if self.ns is not None and self.ns.get('nodal_fields',False):
            delta=delta*torch.cat([torch.ones_like(z),z],1)
        return value+factor*delta

    def forward(self,z):
        if z.requires_grad:
            return original_forward(self,z)
        # Residual calls repeat the same spatial coordinates for every time.
        # Gather exact function values; there is no interpolation or fitting.
        unique,inverse=torch.unique(z.detach(),dim=0,sorted=True,return_inverse=True)
        for zz,value in self._cache:
            if zz.shape==unique.shape and torch.equal(zz,unique):
                return value[inverse]
        with torch.no_grad():
            value=self.initial(unique)
            for factor,net in zip(self.factors,self.terms):
                value=advance(self,unique,value,net,factor)
        if len(self._cache)>=8:self._cache.pop(0)
        self._cache.append((unique.clone(),value.detach()))
        return value[inverse]

    def append_window(self,net,factor):
        frozen=copy.deepcopy(net).eval()
        for p in frozen.parameters():p.requires_grad_(False)
        with torch.no_grad():
            self._cache=[(z,advance(self,z,value,frozen,float(factor)).detach())
                         for z,value in self._cache]
        self.terms.append(frozen)
        self.factors.append(float(factor))

    profile_class.forward=forward
    profile_class.append_window=append_window
    profile_class._incremental_cache_installed=True
