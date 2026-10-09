"""Smooth neural enrichment of one causal window, with exact zero-start transfer."""
import math
import torch
from torch import nn
import v13_parametric_verified as core
from v13_training_v2 import FixedTimeNet

class CausalEnrichedNet(nn.Module):
    revision = 'causal_smooth_experts_v1'
    def __init__(self, base, centers, width=48, depth=2, rank=4, bandwidth=.65):
        super().__init__()
        self.base = base
        self.width, self.depth, self.rank = width, depth, rank
        self.bandwidth = float(bandwidth)
        self.register_buffer('centers', centers.detach().clone())
        self.space = core.branch(8, width, depth, len(centers)*2*rank)
        # Exact identity at initialization; no regression of the previous solution.
        nn.init.zeros_(self.space[-1].weight)
        nn.init.zeros_(self.space[-1].bias)
        self.base.requires_grad_(False)

    def basis(self, s):
        return FixedTimeNet.basis(self, s)

    def features(self, z, pn, context):
        n, nz = context.shape[:2]
        linear = (2*z-1)[None,:,None].expand(n,-1,-1)
        warped = (2*torch.log1p(64*z)/math.log(65)-1)[None,:,None].expand(n,-1,-1)
        x = torch.cat([linear,warped,pn[:,None,:].expand(-1,nz,-1),context],-1)
        values = self.space(x).reshape(n,nz,len(self.centers),2,self.rank)
        weights = torch.softmax(-(pn[:,None,:]-self.centers[None,:,:]).square().sum(-1)/(2*self.bandwidth**2),-1)
        a = (values*weights[:,None,:,None,None]).sum(2)
        qscale=1+(2/3)*pn[:,2];nspc=pn[:,0]+1.5;rho=2*context[...,1]
        gains=torch.stack([qscale[:,None]*(-2*context[...,2]/rho)/.2571,qscale[:,None]/(nspc[:,None]*rho)],-1)
        return a*gains[...,None]

    def correction_grid(self,z,s,pn,context):
        a=self.features(z,pn,context);b,bd=self.basis(s)
        return tuple(torch.einsum('bzcr,tr->btzc',a,v)/math.sqrt(self.rank) for v in (b,bd))

    def grid(self,z,s,pn,context):
        old=self.base.grid(z,s,pn,context);new=self.correction_grid(z,s,pn,context)
        return tuple(x+y for x,y in zip(old,new))

    def terminal(self,z,pn,context):
        a=self.features(z,pn,context);b=self.basis(z.new_ones(1))[0][0]
        return self.base.terminal(z,pn,context)+(a*b).sum(-1)/math.sqrt(self.rank)

    def architecture(self):
        return dict(kind=self.revision,width=self.width,depth=self.depth,rank=self.rank,bandwidth=self.bandwidth,centers=self.centers.detach().cpu().tolist())

class CausalBulkShapeNet(nn.Module):
    """Separate bulk-flow dynamics from zero-mean spatial redistribution.

    Quadrature is exactly the original momentum operator's spatial weights.
    All fields remain neural functions at arbitrary query coordinates.
    """
    revision='causal_bulk_shape_v1'
    def __init__(self,base,centers,zquad,volumes,dt_star,width=64,depth=2,rank=4):
        super().__init__();self.base=base.requires_grad_(False)
        self.width,self.depth,self.rank=width,depth,rank
        self.register_buffer('centers',centers.detach().clone())
        self.register_buffer('zquad',zquad.detach().clone())
        self.register_buffer('volumes',volumes.detach().clone()/volumes.sum())
        self.register_buffer('dt_star',zquad.new_tensor(dt_star))
        self.gspace=core.branch(5,width,depth,rank)
        self.gbulk=core.branch(3,16,depth,rank)
        self.hspace=core.branch(8,width,depth,len(centers)*rank)
        for branch in [self.gspace,self.gbulk,self.hspace]:
            nn.init.zeros_(branch[-1].weight);nn.init.zeros_(branch[-1].bias)
    def basis(self,s):return FixedTimeNet.basis(self,s)
    def spatial_inputs(self,z,pn):
        n=len(pn);nz=len(z)
        return torch.cat([(2*z-1)[None,:,None].expand(n,-1,-1),(2*torch.log1p(64*z)/math.log(65)-1)[None,:,None].expand(n,-1,-1),pn[:,None,:].expand(-1,nz,-1)],-1)
    def flow_coefficients(self,z,pn):
        raw=self.gspace(self.spatial_inputs(z,pn))
        mean=(self.gspace(self.spatial_inputs(self.zquad,pn))*self.volumes[None,:,None]).sum(1)
        return self.gbulk(pn)[:,None,:]+(raw-mean[:,None,:])/self.dt_star
    def features(self,z,pn,context):
        g=self.flow_coefficients(z,pn)
        x=torch.cat([self.spatial_inputs(z,pn),context],-1)
        raw=self.hspace(x).reshape(len(pn),len(z),len(self.centers),self.rank)
        weights=torch.softmax(-(pn[:,None,:]-self.centers[None,:,:]).square().sum(-1)/(2*.65**2),-1)
        h=(raw*weights[:,None,:,None]).sum(2)
        gain=(1+(2/3)*pn[:,2])[:,None]/((pn[:,0]+1.5)[:,None]*(2*context[...,1]))
        return torch.stack([g,h*gain[...,None]],-2)
    def correction_grid(self,z,s,pn,context):
        a=self.features(z,pn,context);b,bd=self.basis(s)
        return tuple(torch.einsum('bzcr,tr->btzc',a,v)/math.sqrt(self.rank) for v in (b,bd))
    def grid(self,z,s,pn,context):
        return tuple(x+y for x,y in zip(self.base.grid(z,s,pn,context),self.correction_grid(z,s,pn,context)))
    def terminal(self,z,pn,context):
        a=self.features(z,pn,context);b=self.basis(z.new_ones(1))[0][0]
        return self.base.terminal(z,pn,context)+(a*b).sum(-1)/math.sqrt(self.rank)
    def architecture(self):
        return dict(kind=self.revision,width=self.width,depth=self.depth,rank=self.rank,dt_star=float(self.dt_star),centers=self.centers.detach().cpu().tolist(),zquad=self.zquad.detach().cpu().tolist(),volumes=self.volumes.detach().cpu().tolist())

class CausalSpectralBulkShapeNet(CausalBulkShapeNet):
    revision='causal_spectral_bulk_shape_v1'
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('frequencies',self.zquad.new_tensor([1.,2.,4.,8.]))
        self.gspace=core.branch(13,self.width,self.depth,self.rank).to(self.zquad)
        self.hspace=core.branch(16,self.width,self.depth,len(self.centers)*self.rank).to(self.zquad)
        for branch in [self.gspace,self.hspace]:
            nn.init.zeros_(branch[-1].weight);nn.init.zeros_(branch[-1].bias)
    def spatial_inputs(self,z,pn):
        raw=super().spatial_inputs(z,pn);phase=torch.pi*z[:,None]*self.frequencies[None,:]
        spectral=torch.cat([phase.sin(),phase.cos()],-1)[None].expand(len(pn),-1,-1)
        return torch.cat([raw,spectral],-1)

class CausalScaledBulkShapeNet(CausalSpectralBulkShapeNet):
    revision='causal_scaled_bulk_shape_v1'
    def __init__(self,*args,physics,**kwargs):
        super().__init__(*args,**kwargs);self.physics=physics
        self.gskip=nn.Linear(13,self.rank,bias=False).to(self.zquad)
        nn.init.zeros_(self.gskip.weight)
    def flow_coefficients(self,z,pn):
        def raw(zz):
            x=self.spatial_inputs(zz,pn)
            return self.gspace(x)+self.gskip(x)
        mean=(raw(self.zquad)*self.volumes[None,:,None]).sum(1)
        rho,chi=self.physics.rho_chi(-(pn[:,0]+1.5))
        gain=(1+(2/3)*pn[:,2])*(-chi/rho)/.2571
        return (self.gbulk(pn)[:,None,:]+(raw(z)-mean[:,None,:])/self.dt_star)*gain[:,None,None]
    def initialize_cold_ramp(self,physical_window):
        # Leading response to the known linear heating ramp, used ONLY as an
        # initial guess for NN weights. All correction weights remain trainable.
        c=self.physics.c;qref=64008*c['beta_pc']/c['Cp_pc']/c['K_FLOW']
        with torch.no_grad():
            self.hspace[-1].bias.reshape(len(self.centers),self.rank)[:,0].fill_(math.sqrt(self.rank)*qref*physical_window/20)
            self.gskip.weight[0,0]=math.sqrt(self.rank)*.2571*qref*physical_window/(20*c['G0_star'])
    def architecture(self):
        result=super().architecture();result['physics_hash']=self.physics.fingerprint;return result

class CausalReferenceContextNet(CausalScaledBulkShapeNet):
    revision='causal_reference_context_v1'
    def features(self,z,pn,context):
        g=self.flow_coefficients(z,pn)
        rho_in,chi_in=self.physics.rho_chi(-(pn[:,0]+1.5))
        reference=torch.stack([torch.zeros_like(rho_in),rho_in/2,chi_in/2],-1)[:,None,:].expand(-1,len(z),-1)
        raw=self.hspace(torch.cat([self.spatial_inputs(z,pn),reference],-1)).reshape(len(pn),len(z),len(self.centers),self.rank)
        weights=torch.softmax(-(pn[:,None,:]-self.centers[None,:,:]).square().sum(-1)/(2*.65**2),-1)
        h=(raw*weights[:,None,:,None]).sum(2)
        gain=(1+(2/3)*pn[:,2])[:,None]/((pn[:,0]+1.5)[:,None]*(2*context[...,1]))
        return torch.stack([g,h*gain[...,None]],-2)

class CausalPowerEnvelopeNet(CausalReferenceContextNet):
    """Known first-ramp time scaling; pilot windows must remain before t=10 s."""
    revision='causal_power_envelope_initial_ramp_v1'
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('heat_envelope_a',self.zquad.new_zeros(()))
    def grid(self,z,s,pn,context):
        value,derivative=super().grid(z,s,pn,context)
        ah=1-self.heat_envelope_a+self.heat_envelope_a*s
        a=torch.stack([torch.ones_like(s),ah],-1)[None,:,None,:]
        da=torch.stack([torch.zeros_like(s),torch.ones_like(s)*self.heat_envelope_a],-1)[None,:,None,:]
        return value*a,derivative*a+value*da
    def architecture(self):
        arch=super().architecture();arch['heat_envelope_a']=float(self.heat_envelope_a);return arch
