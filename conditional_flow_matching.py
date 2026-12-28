from typing import Union
def pad_t_like_x(t,x):
    """
    the problem it solve is the x1*t+(1-t)*x0 shape match
    """
    if isinstance(t,(float, int)):
        # t already can be multiplied directly
        return t
    return t.reshape(-1, *([1] * (x.dim()-1))) # x.dim() return how many axes

class ConditionalFlowMatcher:
    def __init__(self,sigma:Union[float,int] = 0.0): # either type float or type int as the expected type as input arg
        self.sigma = sigma
    
    def compute_mu_t(self,x0,x1,t):
        t = pad_t_like_x(t,x0)
        return t * x1 + (1-t)*x0
    def compute_sigma_t(self, t):
        # del t # delete the reference on purpose here, but will be use by overwritten
        return self.sigma
    def sample_xt(self,x0,x1,t,epsilon):
        """
        draw a sample from probability path N(t*x1+(1-t)*x0,sigma)
        """
        mu_t = self.compute_mu_t(x0,x1,t)
        sigma_t = self.compute_sigma_t(t)
        sigma_t = pad_t_like_x(sigma_t, x0)
        return mu_t + sigma_t(epsilon)
    def compute_conditional_flow(self,x0,x1,t,xt):
        return x1-x0
    def sample_noise_like(self,x):
        return torch.randn_like(x)
    def sample_location_and_conditional_flow(self, x0,x1,t=None, return_noise=False):
        if t is None:
            t = torch.rand(x0.shape[0].type_as(x0))
        eps = self.sample_noise_like(x0)
        xt = self.sample_xt(x0,x1,t,eps)
        ut = self.compute_conditional_flow(x0,x1,t,xt)
        if return_noise:
            return t, xt, ut, eps
        else:
            return t, xt, ut
    def compute_lambda(self,t):
        sigma_t = self.compute_sigma_t(t)
        return 2*sigma_t/(self.sigma**2 + 1e-8)
    