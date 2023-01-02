from scipy.sparse.linalg import eigsh


def ground_state_energy(ham, k=2):
    sp_h = ham.to_sparse()
    eig_vals, _ = eigsh(sp_h, k=2, which="SA")
    print("eigenvalues with scipy sparse:", eig_vals)
    return eig_vals
