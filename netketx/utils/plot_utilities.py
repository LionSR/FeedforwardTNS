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


