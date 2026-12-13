import numpy as np
import h5py
import os


def load_data_from_matlab(filename):
    import mat4py

    data = mat4py.loadmat(filename)
    data_exact = data["data"]
    return data_exact


def load_data_from_hdf5(filename):
    if not os.path.exists(filename):
        return None

    data_exact = {}
    with h5py.File(filename, "r") as f:
        for key in f.keys():
            value = f[key][()]
            if isinstance(value, np.ndarray):
                if value.shape == (1,):
                    data_exact[key] = value.item()
                elif len(value.shape) == 2 and value.shape[1] == 1:
                    data_exact[key] = np.squeeze(value)
                else:
                    data_exact[key] = value
            else:
                data_exact[key] = value

    return data_exact


def load_ED_data(problem, N, params, pbc, dir_exact="../../../QMBenchmarks/ED/Data/"):
    N_exact = N if N <= 16 else 16

    if problem == "Ising1D":
        J, h = params
        params_str = f"J{J}h{h}"
    elif problem == "niIsing1D":
        J, hx, hz = params
        params_str = f"J{J}hx{hx}hz{hz}"
    elif problem == "Ising2D":
        J, h = params
        params_str = f"J{J}h{h}"
    elif problem == "Heis1D":
        J = params[0]
        problem = "Heisenberg1D"
        params_str = f"J{J}h{0.0}"
    elif problem == "Heis2D":
        J = params[0]
        problem = "Heisenberg2D"
        params_str = f"J{J}h{0.0}"
    elif problem == "XY2D":
        J = params[0]
        problem = "XY2D"
        params_str = f"J{J}h{0.0}"
    elif problem == "CSL2D":
        J = params[0]
        problem = "CSL2D"
        params_str = f"J{J}h{0.0}"
    else:
        raise ValueError("Invalid 'problem' argument. Must be 'Ising1D', 'Ising2D', 'Heis1D', 'Heis2D', 'niIsing1D', 'XY2D', 'CSL2D'")

    dir_name = f"{problem}{params_str}"
    filename_ED_renyi = f"{problem}N{N_exact}{params_str}pbc{str(pbc).lower()}_renyi"
    filename_ED_gibbs = f"{problem}N{N_exact}{params_str}pbc{str(pbc).lower()}_gibbs"

    full_filename_ED_renyi = f"{dir_exact}/{dir_name}/{filename_ED_renyi}.hdf5"
    data_ED_renyi = load_data_from_hdf5(full_filename_ED_renyi)
    label_ED_renyi = f"ED(N={N_exact},Renyi)"

    full_filename_ED_gibbs = f"{dir_exact}/{dir_name}/{filename_ED_gibbs}.hdf5"
    data_ED_gibbs = load_data_from_hdf5(full_filename_ED_gibbs)
    label_ED_gibbs = f"ED(N={N_exact},Gibbs)"

    return data_ED_renyi, data_ED_gibbs, label_ED_renyi, label_ED_gibbs


def load_QMC_data(problem, N, params, pbc, dir_exact="../../../QMBenchmarks/QMC/Data_correlation/"):
    if problem == "Ising2D":
        J, h = params
        params_str = f"J{J}h{h}"
    elif problem == "XY2D":
        J, h = params
        params_str = f"J{J}h{h}"
    elif problem == "Heis2D":
        J = params[0]
        problem = "Heisenberg2D"
        params_str = f"J{J}h{0.0}"
    else:
        raise ValueError("Invalid 'problem' argument. Must be 'Ising2D', 'XY2D' or 'Heis2D'.")

    dir_name = f"{problem}{params_str}"
    filename_QMC = f"{problem}N{N}{params_str}pbc{str(pbc).lower()}_gibbs"

    full_filename_QMC = f"{dir_exact}/{dir_name}/{filename_QMC}.h5"
    data_QMC = load_data_from_hdf5(full_filename_QMC)
    label_QMC = f"QMC(N={N})"

    return data_QMC, label_QMC


def load_itensors_data(problem, N, params, pbc, dir_exact="../../../QMBenchmarks/ITensors/Data/"):
    if problem == "Ising1D":
        J, h = params
        params_str = f"J{J}h{h}"
    elif problem == "niIsing1D":
        J, hx, hz = params
        params_str = f"J{J}hx{hx}hz{hz}"
    elif problem == "Heis1D":
        problem = "Heisenberg1D"
        J = params[0]
        params_str = f"J{J}h{0.0}"
    else:
        raise ValueError("Invalid 'problem' argument. Must be 'Ising1D', 'niIsing1D', or 'Heis1D'.")

    dir_name = f"{problem}{params_str}"
    filename_itensors = f"{problem}N{N}{params_str}pbc{str(pbc).lower()}_gibbs_ITensors"

    full_filename_itensors = f"{dir_exact}/{dir_name}/{filename_itensors}.hdf5"
    data_itensors = load_data_from_hdf5(full_filename_itensors)
    label_itensors = f"ITensors(N={N})"

    return data_itensors, label_itensors


def get_exact_groundstate(problem, N, params, pbc):
    if problem in ["Ising1D", "Ising2D"]:
        J, h = params
    elif problem in ["niIsing1D"]:
        J, hx, hz = params
    elif problem in ["Heis1D", "Heis2D", "XY2D"]:
        J = params[0]
    elif problem in ["J1J2"]:
        J1, J2 = params
    elif problem in ["CSL2D"]:
        J, Jc = params

    data_obc = dict([])
    data_pbc = dict([])

    if problem == "Ising1D" and np.abs(J) == 1.0 and np.abs(J) == 1.0:
        data_obc = dict(
            [
                (4, -4.758770483143634),
                (6, -7.296229810558757),
                (8, -9.837951447459407),
                (10, -12.38148999965474),
                (12, -14.925971109908664),
                (14, -17.47100405473172),
                (16, -20.016387900485203),
                (18, -22.562008724831717),
                (20, -25.10779711162367),
                (22, -27.653708347843825),
                (24, -30.199712331300205),
                (40, -50.56830006656609),
                (50, -63.29835549636485),
                (60, -76.02429687460547),
                (80, -101.48437299809731),
                (100, -126.93492558906406),
            ]
        )
        data_pbc = dict(
            [
                (4, -5.226251859505503),
                (6, -7.72740661031255),
                (8, -10.251661790966022),
                (10, -12.784906442999302),
                (12, -15.322595151080804),
                (14, -17.862808540761066),
                (16, -20.40459447475667),
                (18, -22.947426491339716),
                (20, -25.49098968636484),
                (22, -28.035084091368095),
                (24, -30.57957659735682),
                (40, -50.94258552730859),
                (50, -63.67106808388151),
                (60, -76.3970318684365),
                (80, -101.73472906386439),
                (100, -127.26282808950847),
            ]
        )
    elif problem == "niIsing1D":
        data_obc = dict(
            [
                (4, -5.069655723157049),
                (6, -7.730177727047653),
                (8, -10.390285009659182),
                (10, -13.049624257988466),
                (12, -15.708293734673395),
                (14, -18.366430614769847),
                (16, -21.024150897290284),
                (18, -23.68154488697369),
                (20, -26.338681789922774),
                (40, -52.903366752655),
                (50, -66.18408310381626),
                (60, -79.46427403369853),
                (80, -106.024513062721),  # -106.02285167364332
                (100, -132.579505224568),
            ]
        )
        data_pbc = dict(
            [
                (4, -5.434077326258052),
                (6, -8.042094788737753),
                (8, -10.674285805349475),
                (10, -13.316117696301148),
                (12, -15.962844076474376),
                (14, -18.6124198287389),
                (16, -21.26380492006967),
                (18, -23.916408223873184),
                (20, -26.569866076839936),
                (22, -28.035084091368095),
                (40, -53.12217269361338),
                (50, -66.40182131644896),
                (60, -79.51540625029587),
                (80, -106.07367614101224),
                (100, -132.6376044618545),
            ]
        )
    elif problem == "Ising2D" and np.abs(J) == 1.0 and np.abs(h) == 1.5:
        data_obc = dict(
            [
                (4, -6.760008550556146),
                (9, -16.271129971532677),
                (16, -30.517474873065762),
                (36, -72.98842448164592),
                (64, -133.75209893266862),
                (100, -212.7926423446923),
            ]
        )
        data_pbc = dict(
            [
                (4, -6.760008550556151),
                (9, -15.816672346813462),
                (16, -36.55520452568305),
            ]
        )
    elif problem == "Ising2D" and np.abs(J) == 1.0 and np.abs(h) == 2.0:
        data_obc = dict(
            [
                (16, -35.907257620408835),
            ]
        )
        data_pbc = dict(
            [
                (16, -30.517474873065762),
            ]
        )
    elif problem == "Ising2D" and np.abs(J) == 1.0 and np.abs(h) == 2.5:
        data_obc = dict(
            [
                (4, -10.422857362771913),
                (9, -23.836184715904764),
                (16, -42.76465479285501),
                (36, -97.25774784833683),
                (64, -174.14460968468106),
                (100, -273.63006035916897),
            ]
        )
        data_pbc = dict(
            [
                (4, -10.422857362771907),
                (9, -24.045292674751202),
                (16, -45.09436845368028),
            ]
        )
    elif problem == "Ising2D" and np.abs(J) == 1.0 and np.abs(h) == 3.0:
        data_obc = dict(
            [
                (4, -12.346784241457351),
                (9, -28.074198890888855),
                (16, -50.18662388277774),
                (36, -113.5721209679519),
                (64, -202.5087322037501),
                (100, -316.99834557770254),
            ]
        )
        data_pbc = dict(
            [
                (4, -12.34678424145734),
                (9, -28.319684413049316),
                (16, -51.44812913320625),
            ]
        )
    elif problem == "Ising2D" and np.abs(J) == 1.0 and np.abs(h) == 3.5:
        data_obc = dict(
            [
                (4, -14.29426417925227),
                (16, -57.824369486676645),
                (36, -130.61170899083768),
                (64, -232.65631000307152),
                (100, -363.95814328011835),
            ]
        )
        data_pbc = dict(
            [
                # (4, -12.34678424145734),
                # (9, -28.319684413049316),
                # (16, -51.44812913320625),
            ]
        )
    elif problem == "XY2D" and np.abs(J) == 1.0:
        data_obc = dict(
            [
                (4, -5.6568542494923815),
                (9, -14.37497217394974),
                (16, -28.037472980383697),
                (36, -68.11873602043997),
                (64, -125.79989246871781),
                (100, -201.0059707087679),
                # (36, -113.57210639781732),
                # (64, -202.50868871211466),
                # (100, -316.9723530111447),
            ]
        )
        data_pbc = dict(
            [
                (4, -5.65685424949238),
                (9, -10.918210035623213),
                (16, -35.99912631795306),
                (36, -79.588224),
                (64, -140.911616),
                (100, -219.8572),
            ]
        )
    elif problem == "Heis1D":
        data_obc = dict(
            [
                (10, -17.032140829131535),
                (16, -27.646948582300443),
                (18, -1.732669126297 * 18),
                (20, -34.729893337595854),
                (30, -1.748180767720 * 30),
                (40, -1.754147329884 * 40),
                (50, -1.757768822384 * 50),
                (60, -1.760201009701 * 60),
                (80, -1.763261852087 * 80),
                (100, -1.765109595142 * 100),
            ]
        )
        data_pbc = dict(
            [
                (10, -18.061785417968167),
                (16, -28.569185442467198),
                (20, -1.780877305845 * 20),
                (30, -1.776261721140 * 30),
                (40, -70.9860843082512),
                (50, -88.69539608589017),
                (60, -106.41020632566735),
                (80, -141.84795103981074),
                (100, -177.2909502791255),
            ]
        )
    elif problem == "Heis2D":
        data_obc = dict(
            [
                (9, -18.99730903421147),
                (16, -36.75682826077193),
                (36, -86.906648009199),
                (64, -158.403276987020),
                (100, -250.710493256650),
            ]
        )
        data_pbc = dict(
            [
                (9, -17.032140829131535),
                (16, -44.913932833715485),
                (36, -0.678873 * 36 * 4),
                (64, -0.673487 * 64 * 4),
                (100, -0.671549 * 100 * 4),
            ]
        )
    elif problem == "CSL2D":
        data_obc = dict(
            [
                (16, -9.782768388158413),
                # (16, ),
            ]
        )
        data_pbc = dict([])

    data = data_pbc if pbc else data_obc
    if not data or N not in data.keys():
        return None, None

    Egs_exact = data[N]
    Ngs_exact = N

    return Egs_exact, Ngs_exact
