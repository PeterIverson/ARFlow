import torch

# Traditional guidance method with simple body penetration loss
def measurement_cond_fn_dps(x_prev, x_t, x_t_mean, x_0_hat, measurement):
        eps = 1e-8
        r = 1
        rad = 0.5
        loss_colli = 0.0
        w_colli = 1.0
        
        dist = torch.norm(x_0_hat[:,55:56,[0, 2],:] - measurement[:,55:56,[0, 2],:], dim=2)
        dist = torch.clamp(rad - dist, min=0.0)
        loss_colli += dist.sum() / measurement.shape[3] * w_colli
        norm = torch.linalg.norm(loss_colli)
        # print(norm)
        grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]
        # print(grad.shape) # torch.Size([8, 56, 6, 150])
        grad_norm = torch.linalg.norm(grad, dim=[1, 2, 3])
        # print(grad_norm.shape) # torch.Size([8])
        # 我们需要将 grad_norm 重塑为 [batch_size, 1, 1, 1]
        grad_norm = grad_norm.view(-1, 1, 1, 1)
        mix_step = - grad / (grad_norm + eps) * r
        return x_t_mean + mix_step, norm

# Our reprojection guidance method with simple body penetration loss
def measurement_cond_fn(x_prev, x_t, x_t_mean, x_0_hat, measurement):
        eps = 1e-8
        r = 1
        rad = 0.5
        loss_colli = 0.0
        w_colli = 1.0
        
        dist = torch.norm(x_0_hat[:,55:56,[0, 2],:] - measurement[:,55:56,[0, 2],:], dim=2)
        dist = torch.clamp(rad - dist, min=0.0)
        loss_colli += dist.sum() / measurement.shape[3] * w_colli
        norm = torch.linalg.norm(loss_colli)
        # print(norm)
        grad = torch.autograd.grad(outputs=norm, inputs=x_0_hat)[0]
        # print(grad.shape) # torch.Size([8, 56, 6, 150])
        grad_norm = torch.linalg.norm(grad, dim=[1, 2, 3])
        # grad_norm = torch.linalg.norm(grad)
        # print(grad_norm.shape) # torch.Size([8])
        # 我们需要将 grad_norm 重塑为 [batch_size, 1, 1, 1]
        grad_norm = grad_norm.view(-1, 1, 1, 1)
        mix_step = - grad / (grad_norm + eps) * r
        return x_t_mean + mix_step, norm

# You can incorporate other physical constraints sush as footskate loss
def measurement_cond_fn_footskate(x_prev, x_t, x_t_mean, x_0_hat, measurement):
        eps = 1e-8
        r = 1
        rad = 0.5
        loss_colli = 0.0
        w_colli = 1.0
        loss_foot = 0.0
        foot_weight = 0.5

        dist = torch.norm(x_0_hat[:,55:56,[0, 2],:] - measurement[:,55:56,[0, 2],:], dim=2)
        dist = torch.clamp(rad - dist, min=0.0)
        foot_dist = torch.norm(x_0_hat[:, 55:56, [0, 2], 1:] - x_0_hat[:, 55:56, [0, 2], :-1], dim=2)
        loss_colli += dist.sum() / measurement.shape[3] * w_colli
        loss_foot += foot_dist.sum() / (measurement.shape[3] - 1) 
        loss = loss_colli + foot_weight * loss_foot
        norm = torch.linalg.norm(loss)
        # print(norm)
        grad = torch.autograd.grad(outputs=norm, inputs=x_0_hat)[0]
        # print(grad.shape) # torch.Size([8, 56, 6, 150])
        grad_norm = torch.linalg.norm(grad, dim=[1, 2, 3])
        # print(grad_norm.shape) # torch.Size([8])
        # 我们需要将 grad_norm 重塑为 [batch_size, 1, 1, 1]
        grad_norm = grad_norm.view(-1, 1, 1, 1)
        mix_step = - grad / (grad_norm + eps) * r
        return x_t_mean + mix_step, norm


        


