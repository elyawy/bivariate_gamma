import numpy as np
from scipy import stats
from scipy.stats import gamma, multivariate_normal

def bivariate_gamma_copula(alpha, rho, size=1000):
    """
    Generate bivariate gamma with identical marginals using Gaussian copula
    """
    # 1. Generate correlated normal variables
    mean = [0, 0]
    cov = [[1, rho], [rho, 1]]
    z = multivariate_normal.rvs(mean, cov, size=size)
    
    # 2. Transform to uniform via normal CDF
    u = stats.norm.cdf(z)
    
    # 3. Transform to gamma via inverse CDF
    r1 = gamma.ppf(u[:, 0], a=alpha, scale=1/alpha)  # mean=1
    r2 = gamma.ppf(u[:, 1], a=alpha, scale=1/alpha)
    
    return r1, r2

def compute_transition_matrix(alpha, rho, K=4):
    """
    Compute transition matrix M_ij for auto-discrete-gamma model
    """
    # Generate large sample
    r1, r2 = bivariate_gamma_copula(alpha, rho, size=100000)
    
    # Define category boundaries (equal probability)
    boundaries = gamma.ppf(np.linspace(0, 1, K+1), a=alpha, scale=1/alpha)
    boundaries[0] = 0
    boundaries[-1] = np.inf
    
    # Compute transition matrix
    M = np.zeros((K, K))
    
    for i in range(K):
        # Find sites in category i
        mask_i = (r1 >= boundaries[i]) & (r1 < boundaries[i+1])
        r2_given_i = r2[mask_i]
        
        if len(r2_given_i) == 0:
            M[i, :] = 1/K  # uniform if no samples
            continue
            
        for j in range(K):
            # Count transitions from i to j
            count_j = np.sum((r2_given_i >= boundaries[j]) & 
                           (r2_given_i < boundaries[j+1]))
            M[i, j] = count_j / len(r2_given_i)
    
    return M

print(compute_transition_matrix(2.0, 0.7, 10))