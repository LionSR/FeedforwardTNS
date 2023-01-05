import numpy as np
import json, time
import matplotlib.pyplot as plt


## Observables: niIsing


def observables_min(dirName, filename, invT, k=3):
    # data = json.load(open(f"{dirName}/Data/{filename}.log"))
    data = json.load(open(f"Data/{filename}.log"))
    R_hat_NDM = np.array([np.Inf if v is None else v for v in data["Energy"]["R_hat"]])
    print("R_hat^max=", np.max(R_hat_NDM))
    goodIndices = R_hat_NDM < 1.1

    entropy_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Mean"]]
    )[goodIndices]
    entropy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Sigma"]]
    )[goodIndices]
    entropy_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Variance"]]
    )[goodIndices]

    energy_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Mean"]["real"]]
    )[goodIndices]
    energy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Sigma"]]
    )[goodIndices]
    energy_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Variance"]]
    )[goodIndices]

    mx_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Mean"]["real"]]
    )[goodIndices]
    mx_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Sigma"]]
    )[goodIndices]
    mx_tot_var_NDM = np.array(data["mx_tot"]["Variance"])[goodIndices]

    mz_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot"]["Mean"]["real"]]
    )[goodIndices]
    mz_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot"]["Sigma"]]
    )[goodIndices]
    mz_tot_var_NDM = np.array(data["mz_tot"]["Variance"])[goodIndices]

    freeEnergy_NDM = invT * energy_NDM - entropy_NDM
    indices = np.argsort(freeEnergy_NDM)[:k]

    entropy = np.mean(entropy_NDM[indices])
    entropy_sigma = np.mean(entropy_sigma_NDM[indices])
    entropy_var = np.mean(entropy_var_NDM[indices])

    energy = np.mean(energy_NDM[indices])
    energy_sigma = np.mean(energy_sigma_NDM[indices])
    energy_var = np.mean(energy_var_NDM[indices])

    mx_tot = np.mean(mx_tot_NDM[indices])
    mx_tot_sigma = np.mean(mx_tot_sigma_NDM[indices])
    mx_tot_var = np.mean(mx_tot_sigma_NDM[indices])

    mz_tot = np.mean(mz_tot_NDM[indices])
    mz_tot_sigma = np.mean(mz_tot_sigma_NDM[indices])
    mz_tot_var = np.mean(mz_tot_sigma_NDM[indices])

    print(
        f" R_hat={R_hat_NDM[goodIndices][indices]}\n freeEnergy={freeEnergy_NDM[indices]}\n entropy={entropy_NDM[indices]}\n energy={energy_NDM[indices]}\n mz={mz_tot_NDM[indices]}\n mx={mx_tot_NDM[indices]}"
    )

    return (
        entropy,
        energy,
        mz_tot,
        mx_tot,
        entropy_sigma,
        energy_sigma,
        mz_tot_sigma,
        mx_tot_sigma,
        entropy_var,
        energy_var,
        mz_tot_var,
        mx_tot_var,
    )


def observables_XY2D_min(dirName, filename, k=3):
    # data = json.load(open(f"{dirName}/Data/{filename}.log"))
    data = json.load(open(f"Data/{filename}.log"))
    R_hat_NDM = np.array([np.Inf if v is None else v for v in data["Energy"]["R_hat"]])
    print("R_hat^max=", np.max(R_hat_NDM))
    goodIndices = R_hat_NDM < 1.1

    entropy_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Mean"]]
    )[goodIndices]
    entropy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Sigma"]]
    )[goodIndices]
    entropy_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Variance"]]
    )[goodIndices]

    energy_NDM = np.array(data["Energy"]["Mean"]["real"])[goodIndices]

    mx_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Mean"]["real"]]
    )[goodIndices]

    my_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["my_tot"]["Mean"]["real"]]
    )[goodIndices]

    mz_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot"]["Mean"]["real"]]
    )[goodIndices]

    mx_squared_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_squared"]["Mean"]["real"]]
    )[goodIndices]

    my_squared_NDM = np.array(
        [np.Inf if v is None else v for v in data["my_squared"]["Mean"]["real"]]
    )[goodIndices]

    mz_squared_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_squared"]["Mean"]["real"]]
    )[goodIndices]

    indices = np.argsort(freeEnergy_NDM)[:k]
    freeEnergy = np.mean(freeEnergy_NDM[indices])
    energy = np.mean(energy_NDM[indices])
    mx_tot = np.mean(mx_tot_NDM[indices])
    my_tot = np.mean(my_tot_NDM[indices])
    mz_tot = np.mean(mz_tot_NDM[indices])
    mx_squared = np.mean(mx_squared_NDM[indices])
    my_squared = np.mean(my_squared_NDM[indices])
    mz_squared = np.mean(mz_squared_NDM[indices])

    print(
        f" R_hat={R_hat_NDM[goodIndices][-k:]}\n freeEnergy={freeEnergy_NDM[-k:]}\n energy={energy_NDM[-k:]}\n mz={mz_tot_NDM[-k:]}\n mx={mx_tot_NDM[-k:]}"
    )

    return (
        energy,
        mx_tot,
        my_tot,
        mz_tot,
        mx_squared,
        my_squared,
        mz_squared,
        freeEnergy,
    )


def observables_last(dirName, filename, k=3):
    # data = json.load(open(f"{dirName}/Data/{filename}.log"))
    data = json.load(open(f"Data/{filename}.log"))
    R_hat_NDM = np.array([np.Inf if v is None else v for v in data["Energy"]["R_hat"]])
    print("R_hat^max=", np.max(R_hat_NDM))
    goodIndices = R_hat_NDM < 1.1

    entropy_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Mean"]]
    )[goodIndices]
    entropy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Sigma"]]
    )[goodIndices]
    entropy_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Variance"]]
    )[goodIndices]

    energy_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Mean"]["real"]]
    )[goodIndices]
    energy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Sigma"]]
    )[goodIndices]
    energy_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Variance"]]
    )[goodIndices]

    mx_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Mean"]["real"]]
    )[goodIndices]
    mx_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Sigma"]]
    )[goodIndices]
    mx_tot_var_NDM = np.array(data["mx_tot"]["Variance"])[goodIndices]

    mz_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot"]["Mean"]["real"]]
    )[goodIndices]
    mz_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot"]["Sigma"]]
    )[goodIndices]
    mz_tot_var_NDM = np.array(data["mz_tot"]["Variance"])[goodIndices]

    entropy = np.mean(entropy_NDM[-k:])
    entropy_sigma = np.mean(entropy_sigma_NDM[-k:])
    entropy_var = np.mean(entropy_var_NDM[-k:])

    energy = np.mean(energy_NDM[-k:])
    energy_sigma = np.mean(energy_sigma_NDM[-k:])
    energy_var = np.mean(energy_var_NDM[-k:])

    mx_tot = np.mean(mx_tot_NDM[-k:])
    mx_tot_sigma = np.mean(mx_tot_sigma_NDM[-k:])
    mx_tot_var = np.mean(mx_tot_sigma_NDM[-k:])

    mz_tot = np.mean(mz_tot_NDM[-k:])
    mz_tot_sigma = np.mean(mz_tot_sigma_NDM[-k:])
    mz_tot_var = np.mean(mz_tot_sigma_NDM[-k:])

    print(
        f" R_hat={R_hat_NDM[goodIndices][-k:]}\n entropy={entropy_NDM[-k:]}\n energy={energy_NDM[-k:]}\n mz={mz_tot_NDM[-k:]}\n mx={mx_tot_NDM[-k:]}"
    )

    return (
        entropy,
        energy,
        mz_tot,
        mx_tot,
        entropy_sigma,
        energy_sigma,
        mz_tot_sigma,
        mx_tot_sigma,
        entropy_var,
        energy_var,
        mz_tot_var,
        mx_tot_var,
    )


def observables_Heis2D_last(dirName, filename, k=3):
    # data = json.load(open(f"{dirName}/Data/{filename}.log"))
    data = json.load(open(f"Data/{filename}.log"))
    R_hat_NDM = np.array([np.Inf if v is None else v for v in data["Energy"]["R_hat"]])
    goodIndices = R_hat_NDM < 1.1

    entropy_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Mean"]]
    )[goodIndices]
    entropy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Sigma"]]
    )[goodIndices]
    entropy_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Variance"]]
    )[goodIndices]

    energy_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Mean"]["real"]]
    )[goodIndices]
    energy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Sigma"]]
    )[goodIndices]
    energy_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Variance"]]
    )[goodIndices]

    corrxx_NDM = np.array(
        [np.Inf if v is None else v for v in data["corrxx"]["Mean"]["real"]]
    )[goodIndices]
    corrxx_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["corrxx"]["Sigma"]]
    )[goodIndices]
    corrxx_var_NDM = np.array(data["corrxx"]["Variance"])[goodIndices]

    corryy_NDM = np.array(
        [np.Inf if v is None else v for v in data["corryy"]["Mean"]["real"]]
    )[goodIndices]
    corryy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["corryy"]["Sigma"]]
    )[goodIndices]
    corryy_var_NDM = np.array(data["corryy"]["Variance"])[goodIndices]

    corrzz_NDM = np.array(
        [np.Inf if v is None else v for v in data["corrzz"]["Mean"]["real"]]
    )[goodIndices]
    corrzz_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["corrzz"]["Sigma"]]
    )[goodIndices]
    corrzz_var_NDM = np.array(data["corrzz"]["Variance"])[goodIndices]

    mx_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Mean"]["real"]]
    )[goodIndices]
    mx_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Sigma"]]
    )[goodIndices]
    mx_tot_var_NDM = np.array(data["mx_tot"]["Variance"])[goodIndices]

    my_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["my_tot"]["Mean"]["real"]]
    )[goodIndices]
    my_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["my_tot"]["Sigma"]]
    )[goodIndices]
    my_tot_var_NDM = np.array(data["my_tot"]["Variance"])[goodIndices]

    mz_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot"]["Mean"]["real"]]
    )[goodIndices]
    mz_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot"]["Sigma"]]
    )[goodIndices]
    mz_tot_var_NDM = np.array(data["mz_tot"]["Variance"])[goodIndices]

    mx_tot_sign_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot_sign"]["Mean"]["real"]]
    )
    mx_tot_sign_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot_sign"]["Sigma"]]
    )
    mx_tot_sign_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot_sign"]["Variance"]]
    )

    my_tot_sign_NDM = np.array(
        [np.Inf if v is None else v for v in data["my_tot_sign"]["Mean"]["real"]]
    )
    my_tot_sign_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["my_tot_sign"]["Sigma"]]
    )
    my_tot_sign_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["my_tot_sign"]["Variance"]]
    )

    mz_tot_sign_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot_sign"]["Mean"]["real"]]
    )
    mz_tot_sign_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot_sign"]["Sigma"]]
    )
    mz_tot_sign_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot_sign"]["Variance"]]
    )

    entropy = np.mean(entropy_NDM[-k:])
    entropy_sigma = np.mean(entropy_sigma_NDM[-k:])
    entropy_var = np.mean(entropy_var_NDM[-k:])

    energy = np.mean(energy_NDM[-k:])
    energy_sigma = np.mean(energy_sigma_NDM[-k:])
    energy_var = np.mean(energy_var_NDM[-k:])

    corrxx_NDM = np.mean(corrxx_NDM[-k:])
    corrxx_sigma_NDM = np.mean(corrxx_sigma_NDM[-k:])
    corrxx_var_NDM = np.mean(corrxx_var_NDM[-k:])

    corryy_NDM = np.mean(corryy_NDM[-k:])
    corryy_sigma_NDM = np.mean(corryy_sigma_NDM[-k:])
    corryy_var_NDM = np.mean(corryy_var_NDM[-k:])

    corrzz_NDM = np.mean(corrzz_NDM[-k:])
    corrzz_sigma_NDM = np.mean(corrzz_sigma_NDM[-k:])
    corrzz_var_NDM = np.mean(corrzz_var_NDM[-k:])

    mx_tot = np.mean(mx_tot_NDM[-k:])
    mx_tot_sigma = np.mean(mx_tot_sigma_NDM[-k:])
    mx_tot_var = np.mean(mx_tot_var_NDM[-k:])

    my_tot = np.mean(my_tot_NDM[-k:])
    my_tot_sigma = np.mean(my_tot_sigma_NDM[-k:])
    my_tot_var = np.mean(my_tot_var_NDM[-k:])

    mz_tot = np.mean(mz_tot_NDM[-k:])
    mz_tot_sigma = np.mean(mz_tot_sigma_NDM[-k:])
    mz_tot_var = np.mean(mz_tot_var_NDM[-k:])

    mx_tot_sign = np.mean(mx_tot_sign_NDM[-k:])
    mx_tot_sign_sigma = np.mean(mx_tot_sign_sigma_NDM[-k:])
    mx_tot_sign_var = np.mean(mx_tot_sign_var_NDM[-k:])

    my_tot_sign = np.mean(my_tot_sign_NDM[-k:])
    my_tot_sign_sigma = np.mean(my_tot_sign_sigma_NDM[-k:])
    my_tot_sign_var = np.mean(my_tot_sign_var_NDM[-k:])

    mz_tot_sign = np.mean(mz_tot_sign_NDM[-k:])
    mz_tot_sign_sigma = np.mean(mz_tot_sign_sigma_NDM[-k:])
    mz_tot_sign_var = np.mean(mz_tot_sign_var_NDM[-k:])

    print(
        f" R_hat={R_hat_NDM[goodIndices][-k:]}\n entropy={entropy_NDM[-k:]}\n energy={energy_NDM[-k:]}\n mz={mz_tot_NDM[-k:]}\n mx={mx_tot_NDM[-k:]}"
    )

    return (
        entropy,
        energy,
        mx_tot,
        my_tot,
        mz_tot,
        mx_tot_sign,
        my_tot_sign,
        mz_tot_sign,
        entropy_sigma,
        energy_sigma,
        mx_tot_sigma,
        my_tot_sigma,
        mz_tot_sigma,
        mx_tot_sign_sigma,
        my_tot_sign_sigma,
        mz_tot_sign_sigma,
        entropy_var,
        energy_var,
        mx_tot_var,
        my_tot_var,
        mz_tot_var,
        mx_tot_sign_var,
        my_tot_sign_var,
        mz_tot_sign_var,
        corrxx_NDM,
        corrxx_sigma_NDM,
        corrxx_var_NDM,
        corryy_NDM,
        corryy_sigma_NDM,
        corryy_var_NDM,
        corrzz_NDM,
        corrzz_sigma_NDM,
        corrzz_var_NDM,
    )


def observables_Heis2D_last_old(dirName, filename, k=3):
    # data = json.load(open(f"{dirName}/Data/{filename}.log"))
    data = json.load(open(f"Data/{filename}.log"))
    R_hat_NDM = np.array([np.Inf if v is None else v for v in data["Energy"]["R_hat"]])
    goodIndices = R_hat_NDM < 1.1

    entropy_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Mean"]]
    )[goodIndices]
    entropy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Sigma"]]
    )[goodIndices]
    entropy_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Variance"]]
    )[goodIndices]

    energy_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Mean"]["real"]]
    )[goodIndices]
    energy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Sigma"]]
    )[goodIndices]
    energy_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Variance"]]
    )[goodIndices]

    corrxx_NDM = np.array(
        [np.Inf if v is None else v for v in data["corrxx"]["Mean"]["real"]]
    )[goodIndices]
    corrxx_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["corrxx"]["Sigma"]]
    )[goodIndices]
    corrxx_var_NDM = np.array(data["corrxx"]["Variance"])[goodIndices]

    corrzz_NDM = np.array(
        [np.Inf if v is None else v for v in data["corrzz"]["Mean"]["real"]]
    )[goodIndices]
    corrzz_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["corrzz"]["Sigma"]]
    )[goodIndices]
    corrzz_var_NDM = np.array(data["corrzz"]["Variance"])[goodIndices]

    mx_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Mean"]["real"]]
    )[goodIndices]
    mx_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Sigma"]]
    )[goodIndices]
    mx_tot_var_NDM = np.array(data["mx_tot"]["Variance"])[goodIndices]

    mz_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot"]["Mean"]["real"]]
    )[goodIndices]
    mz_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot"]["Sigma"]]
    )[goodIndices]
    mz_tot_var_NDM = np.array(data["mz_tot"]["Variance"])[goodIndices]

    mx_tot_sign_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot_sign"]["Mean"]["real"]]
    )
    mx_tot_sign_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot_sign"]["Sigma"]]
    )
    mx_tot_sign_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot_sign"]["Variance"]]
    )

    mz_tot_sign_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot_sign"]["Mean"]["real"]]
    )
    mz_tot_sign_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot_sign"]["Sigma"]]
    )
    mz_tot_sign_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot_sign"]["Variance"]]
    )

    entropy = np.mean(entropy_NDM[-k:])
    entropy_sigma = np.mean(entropy_sigma_NDM[-k:])
    entropy_var = np.mean(entropy_var_NDM[-k:])

    energy = np.mean(energy_NDM[-k:])
    energy_sigma = np.mean(energy_sigma_NDM[-k:])
    energy_var = np.mean(energy_var_NDM[-k:])

    corrxx_NDM = np.mean(corrxx_NDM[-k:])
    corrxx_sigma_NDM = np.mean(corrxx_sigma_NDM[-k:])
    corrxx_var_NDM = np.mean(corrxx_var_NDM[-k:])

    corrzz_NDM = np.mean(corrzz_NDM[-k:])
    corrzz_sigma_NDM = np.mean(corrzz_sigma_NDM[-k:])
    corrzz_var_NDM = np.mean(corrzz_var_NDM[-k:])

    mx_tot = np.mean(mx_tot_NDM[-k:])
    mx_tot_sigma = np.mean(mx_tot_sigma_NDM[-k:])
    mx_tot_var = np.mean(mx_tot_var_NDM[-k:])

    mz_tot = np.mean(mz_tot_NDM[-k:])
    mz_tot_sigma = np.mean(mz_tot_sigma_NDM[-k:])
    mz_tot_var = np.mean(mz_tot_var_NDM[-k:])

    mx_tot_sign = np.mean(mx_tot_sign_NDM[-k:])
    mx_tot_sign_sigma = np.mean(mx_tot_sign_sigma_NDM[-k:])
    mx_tot_sign_var = np.mean(mx_tot_sign_var_NDM[-k:])

    mz_tot_sign = np.mean(mz_tot_sign_NDM[-k:])
    mz_tot_sign_sigma = np.mean(mz_tot_sign_sigma_NDM[-k:])
    mz_tot_sign_var = np.mean(mz_tot_sign_var_NDM[-k:])

    print(
        f" R_hat={R_hat_NDM[goodIndices][-k:]}\n entropy={entropy_NDM[-k:]}\n energy={energy_NDM[-k:]}\n mz={mz_tot_NDM[-k:]}\n mx={mx_tot_NDM[-k:]}"
    )

    return (
        entropy,
        energy,
        mz_tot,
        mx_tot,
        mx_tot_sign,
        mz_tot_sign,
        entropy_sigma,
        energy_sigma,
        mz_tot_sigma,
        mx_tot_sigma,
        mx_tot_sign_sigma,
        mz_tot_sign_sigma,
        entropy_var,
        energy_var,
        mz_tot_var,
        mx_tot_var,
        mx_tot_sign_var,
        mz_tot_sign_var,
        corrxx_NDM,
        corrxx_sigma_NDM,
        corrxx_var_NDM,
        corrzz_NDM,
        corrzz_sigma_NDM,
        corrzz_var_NDM,
    )


def observables_Heis2D_last_oldold(dirName, filename, k=3):
    # data = json.load(open(f"{dirName}/Data/{filename}.log"))
    data = json.load(open(f"Data/{filename}.log"))
    R_hat_NDM = np.array([np.Inf if v is None else v for v in data["Energy"]["R_hat"]])
    goodIndices = R_hat_NDM < 1.1

    entropy_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Mean"]]
    )[goodIndices]
    entropy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Sigma"]]
    )[goodIndices]
    entropy_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Variance"]]
    )[goodIndices]

    energy_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Mean"]["real"]]
    )[goodIndices]
    energy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Sigma"]]
    )[goodIndices]
    energy_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Variance"]]
    )[goodIndices]

    mx_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Mean"]["real"]]
    )[goodIndices]
    mx_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Sigma"]]
    )[goodIndices]
    mx_tot_var_NDM = np.array(data["mx_tot"]["Variance"])[goodIndices]

    mz_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot"]["Mean"]["real"]]
    )[goodIndices]
    mz_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot"]["Sigma"]]
    )[goodIndices]
    mz_tot_var_NDM = np.array(data["mz_tot"]["Variance"])[goodIndices]

    mx_tot_sign_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot_sign"]["Mean"]["real"]]
    )
    mx_tot_sign_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot_sign"]["Sigma"]]
    )
    mx_tot_sign_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot_sign"]["Variance"]]
    )

    entropy = np.mean(entropy_NDM[-k:])
    entropy_sigma = np.mean(entropy_sigma_NDM[-k:])
    entropy_var = np.mean(entropy_var_NDM[-k:])

    energy = np.mean(energy_NDM[-k:])
    energy_sigma = np.mean(energy_sigma_NDM[-k:])
    energy_var = np.mean(energy_var_NDM[-k:])

    mx_tot = np.mean(mx_tot_NDM[-k:])
    mx_tot_sigma = np.mean(mx_tot_sigma_NDM[-k:])
    mx_tot_var = np.mean(mx_tot_var_NDM[-k:])

    mz_tot = np.mean(mz_tot_NDM[-k:])
    mz_tot_sigma = np.mean(mz_tot_sigma_NDM[-k:])
    mz_tot_var = np.mean(mz_tot_var_NDM[-k:])

    mx_tot_sign = np.mean(mx_tot_sign_NDM[-k:])
    mx_tot_sign_sigma = np.mean(mx_tot_sign_sigma_NDM[-k:])
    mx_tot_sign_var = np.mean(mx_tot_sign_var_NDM[-k:])

    print(
        f" R_hat={R_hat_NDM[goodIndices][-k:]}\n entropy={entropy_NDM[-k:]}\n energy={energy_NDM[-k:]}\n mz={mz_tot_NDM[-k:]}\n mx={mx_tot_NDM[-k:]}"
    )

    return (
        entropy,
        energy,
        mz_tot,
        mx_tot,
        mx_tot_sign,
        entropy_sigma,
        energy_sigma,
        mz_tot_sigma,
        mx_tot_sigma,
        mx_tot_sign_sigma,
        entropy_var,
        energy_var,
        mz_tot_var,
        mx_tot_var,
        mx_tot_sign_var,
    )


## Observables: XY2D


def observables_XY2D_last(dirName, filename, k=3):
    # data = json.load(open(f"{dirName}/Data/{filename}.log"))
    data = json.load(open(f"Data/{filename}.log"))
    R_hat_NDM = np.array([np.Inf if v is None else v for v in data["Energy"]["R_hat"]])
    print("R_hat^max=", np.max(R_hat_NDM))
    goodIndices = R_hat_NDM < 1.1

    entropy_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Mean"]]
    )[goodIndices]
    entropy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Sigma"]]
    )[goodIndices]
    entropy_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["Variance"]]
    )[goodIndices]

    energy_NDM = np.array(data["Energy"]["Mean"]["real"])[goodIndices]
    energy_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Sigma"]]
    )[goodIndices]
    energy_var_NDM = np.array(
        [np.Inf if v is None else v for v in data["Energy"]["Variance"]]
    )[goodIndices]

    mx_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Mean"]["real"]]
    )[goodIndices]
    mx_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Sigma"]]
    )[goodIndices]
    mx_tot_var_NDM = np.array(data["mx_tot"]["Variance"])[goodIndices]

    my_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["my_tot"]["Mean"]["real"]]
    )[goodIndices]
    my_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["my_tot"]["Sigma"]]
    )[goodIndices]
    my_tot_var_NDM = np.array(data["my_tot"]["Variance"])[goodIndices]

    mz_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot"]["Mean"]["real"]]
    )[goodIndices]
    mz_tot_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_tot"]["Sigma"]]
    )[goodIndices]
    mz_tot_var_NDM = np.array(data["mz_tot"]["Variance"])[goodIndices]

    mx_squared_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_squared"]["Mean"]["real"]]
    )[goodIndices]
    mx_squared_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_squared"]["Sigma"]]
    )[goodIndices]
    mx_squared_var_NDM = np.array(data["mx_squared"]["Variance"])[goodIndices]

    my_squared_NDM = np.array(
        [np.Inf if v is None else v for v in data["my_squared"]["Mean"]["real"]]
    )[goodIndices]
    my_squared_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["my_squared"]["Sigma"]]
    )[goodIndices]
    my_squared_var_NDM = np.array(data["my_squared"]["Variance"])[goodIndices]

    mz_squared_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_squared"]["Mean"]["real"]]
    )[goodIndices]
    mz_squared_sigma_NDM = np.array(
        [np.Inf if v is None else v for v in data["mz_squared"]["Sigma"]]
    )[goodIndices]
    mz_squared_var_NDM = np.array(data["mz_squared"]["Variance"])[goodIndices]

    entropy = np.mean(entropy_NDM[-k:])
    entropy_sigma = np.mean(entropy_sigma_NDM[-k:])
    entropy_var = np.mean(entropy_var_NDM[-k:])

    energy = np.mean(energy_NDM[-k:])
    energy_sigma = np.mean(energy_sigma_NDM[-k:])
    energy_var = np.mean(energy_var_NDM[-k:])

    mx_tot = np.mean(mx_tot_NDM[-k:])
    mx_tot_sigma = np.mean(mx_tot_sigma_NDM[-k:])
    mx_tot_var = np.mean(mx_tot_var_NDM[-k:])

    my_tot = np.mean(mx_tot_NDM[-k:])
    my_tot_sigma = np.mean(mx_tot_sigma_NDM[-k:])
    my_tot_var = np.mean(mx_tot_var_NDM[-k:])

    mz_tot = np.mean(mz_tot_NDM[-k:])
    mz_tot_sigma = np.mean(mz_tot_sigma_NDM[-k:])
    mz_tot_var = np.mean(mz_tot_var_NDM[-k:])

    mx_squared = np.mean(mx_squared_NDM[-k:])
    mx_squared_sigma = np.mean(mx_squared_sigma_NDM[-k:])
    mx_squared_var = np.mean(mx_squared_var_NDM[-k:])

    my_squared = np.mean(my_squared_NDM[-k:])
    my_squared_sigma = np.mean(my_squared_sigma_NDM[-k:])
    my_squared_var = np.mean(my_squared_var_NDM[-k:])

    mz_squared = np.mean(mz_squared_NDM[-k:])
    mz_squared_sigma = np.mean(mz_squared_sigma_NDM[-k:])
    mz_squared_var = np.mean(mz_squared_var_NDM[-k:])

    print(
        f" R_hat={R_hat_NDM[goodIndices][-k:]}\n entropy={entropy_NDM[-k:]}\n energy={energy_NDM[-k:]}\n mz={mz_tot_NDM[-k:]}\n mx={mx_tot_NDM[-k:]}"
    )

    return (
        entropy,
        energy,
        mx_tot,
        my_tot,
        mz_tot,
        mx_squared,
        my_squared,
        mz_squared,
        entropy_sigma,
        energy_sigma,
        mx_tot_sigma,
        my_tot_sigma,
        mz_tot_sigma,
        mx_squared_sigma,
        my_squared_sigma,
        mz_squared_sigma,
        entropy_var,
        energy_var,
        mx_tot_var,
        my_tot_var,
        mz_tot_var,
        mx_squared_var,
        my_squared_var,
        mz_squared_var,
    )


def plot_beta(titlestr):
    fig, axs = plt.subplots(2, 2, figsize=(10, 6))

    if problem == "niIsing":
        title_str = f"{problem}(N={N}, J={J}, hx={hx}, hz={hz}), RBM(sr={preconditioner}, alpha={alpha}, beta={beta})"
    elif problem in ["Heis1D", "Heis2D", "XY2D", "Ising2D", "Ising", "CSL2D"]:
        title_str = (
            f"{problem}(N={N}), RBM(sr={preconditioner}, alpha={alpha}, beta={beta})"
        )

    fig.suptitle(title_str)

    ax = axs[0, 0]
    ax.plot(
        invT_list,
        energy_list / N,
        color="blue",
        marker="s",
        alpha=0.5,
        linestyle="None",
        label="RBM",
    )
    if exact_solution:
        ax.plot(
            invT_exact,
            energy_exact / N_exact,
            color="blue",
            alpha=0.5,
            linestyle="-",
            label="ED",
        )
    ax.axhline(
        y=Egs_exact / N,
        xmin=0,
        xmax=np.max(invT_list) + 1,
        linewidth=2,
        color="black",
        label=f"GS (N={N})",
    )
    ax.set_xlim([0, np.max(invT_list)])
    ax.set_ylabel(r"$\langle H \rangle/N$")  # ax.set_xlabel(r'$\beta$')
    ax.legend()

    ax = axs[1, 0]
    ax.plot(
        invT_list,
        freeEnergy_list / N,
        color="grey",
        marker="s",
        alpha=0.5,
        linestyle="None",
        label="RBM",
    )
    if exact_solution:
        ax.plot(
            invT_exact,
            freeEnergy_exact / N_exact,
            color="grey",
            alpha=0.5,
            linestyle="-",
            label="ED",
        )
        ax.set_ylim([np.min(freeEnergy_list / N) - 1, np.max(freeEnergy_list / N) + 1])
    ax.set_xlim([0, np.max(invT_list)])
    ax.set_ylabel(r"$\beta F(\rho)/N$")
    ax.set_xlabel(r"$\beta$")
    ax.legend()

    ax = axs[0, 1]
    ax.plot(
        invT_list,
        mx_squared_list / N,
        color="red",
        marker="o",
        alpha=0.5,
        linestyle="None",
        label="$M_x^2$ (RBM)",
    )
    ax.plot(
        invT_list,
        my_squared_list / N,
        color="purple",
        marker="^",
        alpha=0.5,
        linestyle="None",
        label="$M_y^2$ (RBM)",
    )
    ax.plot(
        invT_list,
        mz_squared_list / N,
        color="green",
        marker="s",
        alpha=0.5,
        linestyle="None",
        label="$M_z^2$ (RBM)",
    )
    # ax.plot(invT_list, mx_tot_list/N, color='red', marker='^',alpha=0.5, linestyle="None", label='$m_x$ (RBM)')
    # ax.plot(invT_list, my_tot_list/N, color='purple', marker='^',alpha=0.5, linestyle="None", label='$m_y$ (RBM)')
    # ax.plot(invT_list, mz_tot_list/N, color='green', marker='o', alpha=0.5, linestyle="None", label='$m_z$ (RBM)')
    # ax.set_ylim([0,2*np.max(my_tot_list/N)])
    if exact_solution:
        ax.plot(
            invT_exact,
            mz_exact / N_exact,
            color="green",
            alpha=0.5,
            linestyle="-",
            label="$m_z$ (ED)",
        )

    ax.set_xlim([0, np.max(invT_list)])
    ax.set_ylabel(r"$\langle O \rangle/N$")  # ax.set_xlabel(r'$\beta$')
    ax.legend()

    ax = axs[1, 1]
    ax.plot(
        invT_list,
        entropy_list / N,
        color="orange",
        marker="s",
        alpha=0.5,
        linestyle="None",
        label="RBM",
    )
    if exact_solution:
        ax.plot(
            invT_exact,
            entropy_exact / N_exact,
            color="orange",
            alpha=0.5,
            linestyle="-",
            label="ED",
        )
    ax.legend()
    ax.set_xlim([0, np.max(invT_list)])
    ax.set_ylabel(r"$S(\rho)/N$")
    ax.set_xlabel(r"$\beta$")
    plt.savefig(
        f"ResultFigs/{problem}_N{N}_Beta_alpha{alpha}beta{beta}_lr{lr}_diagshift{diag_shift}_niters{n_iters}.pdf"
    )


def plot_optimization(invT, show=False):
    title_str = f"{problem}(N={N}, $J$={J}, $h_x$={hx}, $h_z$={hz}, $\\beta$={invT}), RBM(sr={preconditioner}, alpha={alpha}, beta={beta})"

    data = json.load(open(f"Data/{filename}.log"))
    iters_NDM = np.array(data["Energy"]["iters"])
    energy_NDM = np.array(data["Energy"]["Mean"]["real"])
    mz_tot_NDM = np.array(data["mz_tot"]["Mean"]["real"])
    # mx_tot_NDM = np.array(data['mx_tot']["Mean"]["real"])
    mx_tot_NDM = np.array(
        [np.Inf if v is None else v for v in data["mx_tot"]["Mean"]["real"]]
    )
    freeEnergy_NDM = np.array(
        [np.Inf if v is None else v for v in data["FreeEnergy"]["value"]]
    )
    R_hat_NDM = np.array([np.Inf if v is None else v for v in data["Energy"]["R_hat"]])
    entropy_NDM = -freeEnergy_NDM + invT * energy_NDM

    title_str = f"{problem}(N={N}, $\\beta$={invT}), RBM(sr={preconditioner}, alpha={alpha}, beta={beta})"
    fig, axs = plt.subplots(2, 2, figsize=(10, 6))
    fig.suptitle(title_str)
    ax = axs[0, 0]
    ax.plot(
        iters_NDM,
        freeEnergy_NDM / N,
        color="black",
        marker="s",
        markersize=3,
        alpha=0.5,
        linestyle="-",
    )
    ax.set_ylabel(r"$\beta F(\rho)/N$")
    # ax.set_xlabel('Iterations')

    ax = axs[1, 0]
    ax.plot(
        iters_NDM,
        entropy_NDM / N,
        color="orange",
        marker="s",
        markersize=3,
        alpha=0.5,
        linestyle="None",
    )
    ax.set_ylabel(r"$S(\rho)/N$")
    ax.set_xlabel("Iterations")

    ax = axs[0, 1]
    ax.plot(
        iters_NDM,
        mx_tot_NDM / N,
        marker="s",
        color="red",
        markersize=3,
        alpha=0.5,
        linestyle="-",
        label="$m_x/N$",
    )
    ax.plot(
        iters_NDM,
        mz_tot_NDM / N,
        marker="s",
        color="green",
        markersize=3,
        alpha=0.5,
        linestyle="-",
        label="$m_z/N$",
    )
    ax.plot(
        iters_NDM,
        energy_NDM / N,
        marker="s",
        color="blue",
        markersize=3,
        alpha=0.5,
        linestyle="-",
        label="$E/N$",
    )
    ax.set_ylabel(r"Observables")
    ax.legend()

    ax = axs[1, 1]
    ax.plot(
        iters_NDM,
        R_hat_NDM,
        color="grey",
        marker="s",
        markersize=3,
        alpha=0.5,
        linestyle="None",
    )
    ax.set_ylabel(r"$R_{hat}$")
    ax.set_xlabel("Iterations")

    plt.savefig(
        f"Figs/{problem}_N{N}_invT{invT}_alpha{alpha}beta{beta}_lr{lr}_diagshift{diag_shift}_niters{n_iters}.pdf"
    )
    if show == False:
        plt.close()
