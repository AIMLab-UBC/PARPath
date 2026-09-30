import numpy as np
import torch

SMALL_NUM = np.log(1e-45)


def cox_loss(survtime, censor, partial, hazard_pred, decoupling=False):
    """Cox proportional-hazards loss.

    Computes the negative mean partial log-likelihood over a batch of
    survival times, with support for left-truncation (``partial``) and
    optional diagonal exclusion (``decoupling``).

    Arguments
    ---------
    survtime : (batch,) Tensor
        Observed survival or follow-up time per sample.
    censor : (batch,) Tensor
        1 if the event was observed, 0 if right-censored.
    partial : (batch,) Tensor
        Left-truncation indicator; samples with 1 are excluded from the mean.
    hazard_pred : (batch,) Tensor
        Predicted log hazard ratio per sample.
    decoupling : bool
        If True, exclude self-comparison terms from the risk set.

    Returns
    -------
    torch.Tensor
        Scalar negative mean partial log-likelihood.

    Note: this implementation is pending and currently raises
    ``NotImplementedError``.
    """
    raise NotImplementedError("cox_loss is not yet implemented.")


def nll_loss(hazards, S, Y, c, alpha=0.15, eps=1e-7):
    batch_size = len(Y)
    Y = Y.view(batch_size, 1)  # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float()  # censorship status, 0 or 1
    if S is None:
        S = torch.cumprod(1 - hazards, dim=1)  # surival is cumulative product of 1 - hazards
    # without padding, S(0) = S[0], h(0) = h[0]
    S_padded = torch.cat([torch.ones_like(c), S], 1)  # S(-1) = 0, all patients are alive from (-inf, 0) by definition
    # after padding, S(0) = S[1], S(1) = S[2], etc, h(0) = h[0]
    # h[y] = h(1)
    # S[1] = S(1)
    uncensored_loss = -(1 - c) * (torch.log(torch.gather(S_padded, 1, Y).clamp(min=eps)) + torch.log(
        torch.gather(hazards, 1, Y).clamp(min=eps)))
    censored_loss = - c * torch.log(torch.gather(S_padded, 1, Y + 1).clamp(min=eps))
    neg_l = censored_loss + uncensored_loss
    loss = (1 - alpha) * neg_l + alpha * uncensored_loss
    loss = loss.mean()
    return loss
