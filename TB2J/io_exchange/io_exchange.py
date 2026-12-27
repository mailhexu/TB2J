"""
IO module. called io_xml for historical reason.
write not only xml output.
- xml
- multibinit input template
- vampire inputs
- uppasd inputs (not tested yet)
- tom's asd inputs.
"""

# matplotlib.use("Agg")
import gc
import os
import pickle
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

from TB2J.io_exchange.io_txt import write_Jq_info
from TB2J.Jtensor import combine_J_tensor
from TB2J.kpoints import monkhorst_pack
from TB2J.spinham.spin_api import SpinModel
from TB2J.utils import symbol_number
from TB2J.versioninfo import __version__


@dataclass(frozen=True)
class ResultsPlan:
    """Planned targets and leaf paths; omitted paths are not ownership proof.

    After successful ``write_all``, written paths identify this invocation's
    output. An omitted path is only a stale candidate; deleting it requires
    separate evidence that a previous TB2J invocation owned that path.
    """

    written: tuple[str, ...]
    omitted: tuple[tuple[str, str], ...]
    written_paths: tuple[str, ...]
    omitted_paths: tuple[str, ...]


_RESULT_TARGET_FILES = {
    "Multibinit": (
        "Multibinit/mb.files",
        "Multibinit/mb.in",
        "Multibinit/exchange.xml",
    ),
    "TomASD": ("TomASD/exchange.ucf", "TomASD/exchange.exch"),
    "Vampire": ("Vampire/vampire.UCF", "Vampire/vampire.mat", "Vampire/input"),
    "ESPInS": ("ESPInS/espins.in",),
}


class SpinIO(object):
    def __init__(
        self,
        atoms,
        spinat,
        charges,
        index_spin,
        orbital_names={},
        colinear=True,
        distance_dict=None,
        exchange_Jdict=None,
        Jiso_orb=None,
        DMI_orb=None,
        Jani_orb=None,
        dJdx=None,
        dJdx2=None,
        dmi_ddict=None,
        Jani_dict=None,
        biquadratic_Jdict=None,
        debug_dict=None,
        k1=None,
        k1dir=None,
        NJT_Jdict=None,
        NJT_ddict=None,
        damping=None,
        gyro_ratio=None,
        write_experimental=True,
        description=None,
        standardize_Jani=False,
        sia_tensor=None,
        dJdx_orb=None,
    ):
        """
        :param atoms: Ase atoms structure.
        :param spinat: spin for each atom. (3*natom)
        :param charges: charges for each atom (natom)
        :param index_spin: index of spin in the spin potential for each atom.
        :param colinear: whether the parameters are for a colinear wannier calculation.
        :param distance_dict: {(R, i,j ): distance} , here i and j are spin indices
        :param exchange_Jdict: {(R, i,j): J}
        :param Jiso_orb: {(R, i,j): J_orb}
        :param DMI_orb: {(R, i,j): D_orb}
        :param Jani_orb: {(R, i,j): Jani_orb}
        :param dJdx: {(R, i,j): dJdx}
        :param dJdx2: {(R, i,j): dJdx2}
        :param dmi_ddict:{(R, i,j): DMI}
        :param Jani_dict: {(R, i,j): Jani'}, Jani is a 3*3 matrix
        :param biqudratic_Jdict: {(R, i,j ): J}
        :param k1: single ion anisotropy amplitude.o
        :param kdir: directio of k1
        :param NJT_Jdict: exhange calculated using NJT method
        :param NJT_ddict: DMI calculated using NJT method
        :param damping: damping factor
        :param gyro_ratio:  gyromagnetic ratio
        :param write_experimental: write_experimental data to output files
        :param description: add some description into the xml file.
        :param sia_tensor: single ion anisotropy tensor, dictionary {i: 3x3 tensor}
        """
        self.atoms = atoms  #: atomic structures, ase.Atoms object
        self.index_spin = index_spin
        #: index of spin linked to atoms. -1 if non-magnetic
        self.spinat = spinat  #: spin for each atom. shape of (natom, 3)
        self.colinear = colinear  #: If the calculation is collinear or not
        if (
            self.colinear
            and isinstance(self.spinat, np.ndarray)
            and self.spinat.shape[1] == 3
        ):
            self.magmoms = np.array(self.spinat)[:, 2]
        self.charges = charges
        #: A dictionary of distances, the keys are (i,j, R),
        # where i and j are spin index and R is the cell index,
        # a tuple of three integers.
        self.distance_dict = distance_dict
        self._ind_atoms = {}  #: The index of atom for each spin.
        for iatom, ispin in enumerate(self.index_spin):
            if ispin >= 0:
                self._ind_atoms[ispin] = iatom

        if exchange_Jdict is not None:
            #: The dictionary of :math:`J_{ij}(R)`, the keys are (i,j, R),
            # where R is a tuple, and the value is the isotropic exchange
            self.exchange_Jdict = exchange_Jdict
        else:
            self.exchange_Jdict = None

        self.Jiso_orb = Jiso_orb

        self.DMI_orb = DMI_orb
        self.Jani_orb = Jani_orb

        self.dJdx = dJdx
        self.dJdx2 = dJdx2
        self.dJdx_orb = dJdx_orb

        if dmi_ddict is not None:
            #: The dictionary of DMI. the key is the same as exchange_Jdict, the values are 3-d vectors (Dx, Dy, Dz).
            self.dmi_ddict = dmi_ddict
        else:
            self.dmi_ddict = None

        if Jani_dict is not None:
            #: The dictionary of anisotropic exchange. The vlaues are matrices of shape (3,3).
            self.Jani_dict = Jani_dict
        else:
            self.Jani_dict = None

        if k1 is not None and k1dir is not None:
            # Convert uniaxial anisotropy to SIA tensor
            if sia_tensor is None:
                sia_tensor = {}
            for i, (K, axis) in enumerate(zip(k1, k1dir)):
                if abs(K) > 1e-10:
                    e = np.array(axis)
                    norm = np.linalg.norm(e)
                    if norm > 1e-6:
                        e = e / norm
                        # A = K * e * e^T
                        A = K * np.outer(e, e)
                        if i in sia_tensor:
                            sia_tensor[i] += A
                        else:
                            sia_tensor[i] = A
            # Clear k1 and k1dir as they are now integrated into sia_tensor
            k1 = None
            k1dir = None

        if k1 is not None and k1dir is not None:
            self.has_uniaxial_anistropy = True
            self.k1 = k1
            self.k1dir = k1dir
        else:
            self.has_uniaxial_anistropy = False
            self.k1 = None
            self.k1dir = None

        self.has_biquadratic = not (
            biquadratic_Jdict == {} or biquadratic_Jdict is None
        )

        self.biquadratic_Jdict = biquadratic_Jdict

        if sia_tensor is not None:
            self.has_sia_tensor = True
            self.sia_tensor = sia_tensor
        else:
            self.has_sia_tensor = False
            self.sia_tensor = None

        if NJT_ddict is not None:
            self.has_NJT_dmi = True
        self.NJT_ddict = NJT_ddict

        if NJT_Jdict is not None:
            self.has_NJT_exchange = True
        self.NJT_Jdict = NJT_Jdict

        natom = len(self.atoms)
        if gyro_ratio is None:
            self.gyro_ratio = [1.0] * natom  #: Gyromagnetic ratio for each atom
        elif isinstance(gyro_ratio, Iterable):
            self.gyro_ratio = gyro_ratio
        else:
            self.gyro_ratio = [gyro_ratio] * natom

        if damping is None:
            self.damping = [1.0] * natom  # damping factor for each atom
        elif isinstance(damping, Iterable):
            self.damping = damping
        else:
            self.damping = [damping] * natom

        self.debug_dict = debug_dict

        self.write_experimental = write_experimental

        now = datetime.now()
        self.description = f"""Exchange parameters generated by TB2J {__version__}
Generation time: {now.strftime("%y/%m/%d %H:%M:%S")}
"""
        if description is not None:
            self.description += description

        self.orbital_names = orbital_names
        self.TB2J_version = __version__

    @property
    def has_exchange(self):
        return self.exchange_Jdict is not None

    @property
    def has_dmi(self):
        return self.dmi_ddict is not None

    @property
    def has_bilinear(self):
        return self.Jani_dict is not None

    def _build_Rlist(self):
        """Rebuild sparse pair translations and all declared magnetic spins."""
        Rset = {(0, 0, 0)}  # retain the onsite image even for empty models
        ispin_set = {i for i in self.index_spin if i >= 0}
        for channel in ("exchange_Jdict", "dmi_ddict", "Jani_dict"):
            pairs = getattr(self, channel, None)
            if pairs is None:
                continue
            for key in pairs:
                R, i, j = key
                for endpoint in (i, j):
                    if endpoint not in ispin_set:
                        raise ValueError(
                            f"{channel} key {key!r}: spin index {endpoint!r} "
                            "is not declared by index_spin"
                        )
                Rset.add(R)
        self.Rlist = sorted(Rset)
        self.ispin_list = sorted(ispin_set)
        self.nspin = len(self.ispin_list)
        if self.ispin_list and self.ispin_list[-1] != self.nspin - 1:
            raise ValueError(
                "index_spin must declare contiguous spin indices from zero"
            )

    def _build_ind_atoms(self):
        self._ind_atoms = {}  #: The index of atom for each spin.
        for iatom, ispin in enumerate(self.index_spin):
            if ispin >= 0:
                self._ind_atoms[ispin] = iatom

    @property
    def ind_atoms(self):
        if not self._ind_atoms:
            self._build_ind_atoms()
        return self._ind_atoms

    def iatom(self, i):
        return self.ind_atoms[i]

    def get_spin_ispin(self, i):
        return self.spinat[self.iatom(i)]

    def get_symbol_number_ispin(self, symnum):
        """
        Return the spin index for a given symbol number.
        """
        symdict = symbol_number(self.atoms)
        return self.index_spin[symdict[symnum]]

    def i_spin(self, i):
        if isinstance(i, (int, np.integer)):
            return int(i)
        elif isinstance(i, str):
            return self.get_symbol_number_ispin(i)
        else:
            raise ValueError(
                f"i must be either an integer or a string. Got {type(i)}: {i}"
            )

    def get_charge_ispin(self, i):
        i = self.i_spin(i)
        return self.charges[self.iatom(i)]

    def get_magnetic_moments(self):
        """Get magnetic moments for magnetic atoms only.

        Returns
        -------
        np.ndarray
            Array of shape (n_magnetic_atoms, 3) containing the magnetic moments.
            For collinear calculations, only the z component is meaningful.
        """
        mag_atoms = [i for i, idx in enumerate(self.index_spin) if idx >= 0]
        if self.spinat.ndim == 1:  # Handle collinear case with only z-component
            moments = np.zeros((len(mag_atoms), 3))
            moments[:, 2] = self.spinat[mag_atoms]
            return moments
        else:  # Full 3D magnetic moments
            return self.spinat[mag_atoms]

    def get_spin_iatom(self, iatom):
        return self.spinat[iatom]

    def get_charge_iatom(self, iatom):
        return self.charges[iatom]

    def ijR_index_spin_to_atom(self, i, j, R):
        return (self.iatom(i), self.iatom(j), R)

    def ijR_index_atom_to_spin(self, iatom, jatom, R):
        return (self.index_spin[iatom], self.index_spin[jatom], R)

    def ijR_list(self):
        return [(i, j, R) for R, i, j in self.exchange_Jdict]

    def ijR_list_index_atom(self):
        return [self.ijR_index_spin_to_atom(i, j, R) for R, i, j in self.exchange_Jdict]

    def get_J(self, i, j, R, default=None):
        i = self.i_spin(i)
        j = self.i_spin(j)
        key = (
            tuple(R),
            i,
            j,
        )
        if self.exchange_Jdict is not None and key in self.exchange_Jdict:
            return np.real(self.exchange_Jdict[key])
        else:
            return default

    def get_Jiso(self, i, j, R, default=None):
        i = self.i_spin(i)
        j = self.i_spin(j)
        key = (
            tuple(R),
            i,
            j,
        )
        if self.exchange_Jdict is not None and key in self.exchange_Jdict:
            return np.real(self.exchange_Jdict[key])
        else:
            return default

    def get_DMI(self, i, j, R, default=None):
        i = self.i_spin(i)
        j = self.i_spin(j)
        key = (
            tuple(R),
            i,
            j,
        )
        if self.dmi_ddict is not None and key in self.dmi_ddict:
            return self.dmi_ddict[(tuple(R), i, j)]
        else:
            return default

    def get_Jani(self, i, j, R, default=None):
        """
        Return the anisotropic exchange tensor for atom i and j, and cell R.
        param i : spin index i
        param j: spin index j
        param R (tuple of integers): cell index R
        """
        i = self.i_spin(i)
        j = self.i_spin(j)
        key = (
            tuple(R),
            i,
            j,
        )
        if self.Jani_dict is not None and key in self.Jani_dict:
            return self.Jani_dict[(tuple(R), i, j)]
        else:
            return default

    def get_J_tensor(self, i, j, R, Jiso=True, Jani=True, DMI=True, SIA=True):
        """
        Return the full exchange tensor for atom i and j, and cell R.
        param i : spin index i
        param j: spin index j
        param R (tuple of integers): cell index R
        """
        # MathDoc: tb2j/spacegroup-exchange-symmetrization
        i = self.i_spin(i)
        j = self.i_spin(j)
        J = D = Ja = None
        if Jiso:
            J = self.get_Jiso(i, j, R)
        if DMI:
            D = self.get_DMI(i, j, R)
        if Jani:
            Ja = self.get_Jani(i, j, R)
        Jtensor = combine_J_tensor(Jiso=J, D=D, Jani=Ja)
        if SIA and i == j and np.linalg.norm(R) < 0.001:
            if (
                self.has_sia_tensor
                and self.sia_tensor is not None
                and i in self.sia_tensor
            ):
                Jtensor += self.sia_tensor[i]
            elif (
                self.has_uniaxial_anistropy
                and self.k1 is not None
                and self.k1dir is not None
                and i < len(self.k1)
                and abs(self.k1[i]) > 1e-12
            ):
                e = np.array(self.k1dir[i])
                norm = np.linalg.norm(e)
                if norm > 1e-10:
                    e = e / norm
                    A = self.k1[i] * np.outer(e, e)
                    Jtensor += A

        return Jtensor

    def get_full_Jtensor_for_one_R_i3j3(
        self, R, Jiso=True, Jani=True, DMI=True, SIA=True
    ):
        """
        Return the full exchange tensor of all i and j for cell R.

        Parameters
        ----------
        R : tuple of integers
            cell index R

        Returns
        -------
        Jmat : numpy.ndarray
            (3*nspin, 3*nspin) matrix.
        """
        n3 = self.nspin * 3
        Jmat = np.zeros((n3, n3), dtype=float)
        for i in range(self.nspin):
            for j in range(self.nspin):
                Jmat[i * 3 : i * 3 + 3, j * 3 : j * 3 + 3] = self.get_J_tensor(
                    i, j, R, Jiso=Jiso, Jani=Jani, DMI=DMI, SIA=SIA
                )
        return Jmat

    def get_full_Jtensor_for_one_R_ij33(
        self, R, Jiso=True, Jani=True, DMI=True, SIA=True
    ):
        """
        Return the full exchange tensor of all i and j for cell R.

        Parameters
        ----------
        R : tuple of integers
            cell index R

        Returns
        -------
        Jmat : numpy.ndarray
            (nspin, nspin, 3, 3) matrix.
        """
        n = self.nspin
        Jmat = np.zeros((n, n, 3, 3), dtype=float)
        for i in range(self.nspin):
            for j in range(self.nspin):
                Jmat[i, j, :, :] = self.get_J_tensor(
                    i, j, R, Jiso=Jiso, Jani=Jani, DMI=DMI, SIA=SIA
                )
        return Jmat

    def get_full_Jtensor_for_one_R_ij(
        self,
        R,
        Jiso=True,
        Jani=True,
        DMI=True,
        SIA=True,
    ):
        """
        Return the full exchange tensor of all i and j for cell R.

        Parameters
        ----------
        R : tuple of integers
            cell index R

        Returns
        -------
        Jmat : numpy.ndarray
            (nspin, nspin) matrix.
        """
        if Jani or DMI or SIA:
            raise ValueError(
                "Jani, DMI and SIA are not supported for this method. Use get_full_Jtensor_for_one_R_ij33 instead."
            )
        n = self.nspin
        Jmat = np.zeros((n, n), dtype=float)
        for i in range(self.nspin):
            for j in range(self.nspin):
                J = self.get_Jiso(i, j, R)
                if J is not None:
                    Jmat[i, j] = J
        return Jmat

    def get_full_Jtensor_for_Rlist(
        self, asr=False, Jiso=True, Jani=True, DMI=True, SIA=True, order="i3j3"
    ):
        n = self.nspin
        n3 = n * 3
        nR = len(self.Rlist)
        if order == "i3j3":
            Jmat = np.zeros((nR, n3, n3), dtype=float)
            for iR, R in enumerate(self.Rlist):
                Jmat[iR] = self.get_full_Jtensor_for_one_R_i3j3(
                    R, Jiso=Jiso, Jani=Jani, DMI=DMI, SIA=SIA
                )
            if asr:
                iR0 = np.argmin(np.linalg.norm(self.Rlist, axis=1))
                assert np.linalg.norm(self.Rlist[iR0]) == 0
                for i in range(n3):
                    sum_JRi = np.sum(np.sum(Jmat, axis=0)[i])
                    Jmat[iR0][i, :, i, :] -= sum_JRi

        elif order == "ij33":
            Jmat = np.zeros((nR, n, n, 3, 3), dtype=float)
            for iR, R in enumerate(self.Rlist):
                Jmat[iR] = self.get_full_Jtensor_for_one_R_ij33(
                    R, Jiso=Jiso, Jani=Jani, DMI=DMI, SIA=SIA
                )
            if asr:
                iR0 = np.argmin(np.linalg.norm(self.Rlist, axis=1))
                assert np.linalg.norm(self.Rlist[iR0]) == 0
                for i in range(n):
                    sum_JRi = np.sum(np.sum(Jmat, axis=0)[i])
                    Jmat[iR0][i, i] -= sum_JRi
        elif order == "i3j3_2D":
            Jmat = np.zeros((nR, n3, n3), dtype=float)
            for iR, R in enumerate(self.Rlist):
                print(f"R={R}")
                Jmat[iR] = self.get_full_Jtensor_for_one_R_i3j3(
                    R, Jiso=Jiso, Jani=Jani, DMI=DMI, SIA=SIA
                ).reshape((n3, n3))
            if asr:
                iR0 = np.argmin(np.linalg.norm(self.Rlist, axis=1))
                assert np.linalg.norm(self.Rlist[iR0]) == 0
                sum_JR = np.sum(np.sum(Jmat, axis=0), axis=0)
                print(sum_JR)
                for i in range(n3):
                    Jmat[iR0][i, i] -= sum_JR[i]
        elif order == "ij":
            Jmat = np.zeros((nR, n, n), dtype=float)
            for iR, R in enumerate(self.Rlist):
                Jmat[iR] = self.get_full_Jtensor_for_one_R_ij(
                    R, Jiso=Jiso, Jani=Jani, DMI=DMI, SIA=SIA
                )
            if asr:
                iR0 = np.argmin(np.linalg.norm(self.Rlist, axis=1))
                assert np.linalg.norm(self.Rlist[iR0]) == 0
                # check if Jmat has NaN values
                # sum_JR = np.sum(np.sum(Jmat, axis=0), axis=0)
                # sum over axis 0 and 1
                sum_JR = np.sum(Jmat, axis=(0, 1))
                for i in range(n):
                    Jmat[iR0][i, i] -= sum_JR[i]
        else:
            raise ValueError(
                "order must be either 'i3j3' or 'ij33', or 'i3j3_2D', or 'ij'."
            )
        return Jmat

    def write_pickle(self, path="TB2J_results", fname="TB2J.pickle"):
        if not os.path.exists(path):
            os.makedirs(path)
        fname = os.path.join(path, fname)
        with open(fname, "wb") as myfile:
            pickle.dump(self.__dict__, myfile)

    @classmethod
    def load_pickle(cls, path="TB2J_results", fname="TB2J.pickle"):
        fname = os.path.join(path, fname)
        with open(fname, "rb") as myfile:
            d = pickle.load(myfile)
        obj = cls(
            atoms=d["atoms"],
            spinat=d["spinat"],
            charges=d["charges"],
            index_spin=d["index_spin"],
        )
        obj.__dict__.update(d)
        obj._build_Rlist()
        return obj

    def results_plan(self):
        """Validate the model and plan faithful standard results before writing."""
        from .shells import _numbers, _transform_native_key

        natom = len(self.atoms)
        indices = self.index_spin
        if len(indices) != natom or any(
            isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
            for i in indices
        ):
            raise ValueError("index_spin must contain one integer per atom")
        active = sorted(i for i in indices if i >= 0)
        if active != list(range(len(active))):
            raise ValueError("index_spin must declare contiguous unique spins")
        spin_to_atom = {i: atom for atom, i in enumerate(indices) if i >= 0}
        cell = _numbers(self.atoms.cell.array, (3, 3), "cell")
        if abs(np.linalg.det(cell)) < np.finfo(float).tiny:
            raise ValueError("cell must be nonsingular")
        _numbers(self.atoms.positions, (natom, 3), "positions")
        from io import StringIO

        self.atoms.write(StringIO(), format="vasp", vasp5=True)
        legacy_sia = False
        if self.has_uniaxial_anistropy:
            amplitudes = _numbers(self.k1, (len(active),), "k1")
            _numbers(self.k1dir, (len(active), 3), "k1dir")
            legacy_sia = bool(np.any(amplitudes != 0))
        for name, shape in (
            ("spinat", (natom, 3)),
            ("charges", (natom,)),
            ("damping", (natom,)),
            ("gyro_ratio", (natom,)),
        ):
            value = getattr(self, name, None)
            if value is not None:
                _numbers(value, shape, name)
        keys = set()
        for name, shape in (
            ("exchange_Jdict", ()),
            ("dmi_ddict", (3,)),
            ("Jani_dict", (3, 3)),
        ):
            channel = getattr(self, name, None)
            if channel is None:
                continue
            if not isinstance(channel, dict):
                raise ValueError(f"{name} must be a pair dictionary")
            for key, value in channel.items():
                _transform_native_key(name, key, spin_to_atom)
                _numbers(value, shape, f"{name} {key!r}")
                keys.add(key)
        if not keys:
            raise ValueError("at least one exchange pair is required")
        distances = self.distance_dict or {}
        for key in keys & distances.keys():
            vector, distance = distances[key]
            _numbers(vector, (3,), f"distance_dict {key!r} vector")
            _numbers(distance, (), f"distance_dict {key!r} distance")

        omitted = []
        moments = None if self.spinat is None else np.asarray(self.spinat)
        invalid_spin = moments is None or any(
            np.linalg.norm(moments[spin_to_atom[i]]) == 0 for i in active
        )

        def present(name):
            return bool(getattr(self, name, None))

        unsupported = any(
            present(name)
            for name in ("biquadratic_Jdict", "NJT_Jdict", "NJT_ddict", "sia_tensor")
        )
        iso_keys = set(self.exchange_Jdict or {})
        extra_support = any(
            set(getattr(self, name, None) or {}) - iso_keys
            for name in ("dmi_ddict", "Jani_dict")
        )
        spin_order = [i for i in indices if i >= 0]
        permuted_mapping = spin_order != list(range(len(spin_order)))
        written = ["TB2J.pickle", "structure.vasp", "exchange.out", "JvsR.pdf"]
        orbital = [
            getattr(self, name, None)
            for name in ("Jiso_orb", "DMI_orb", "Jani_orb", "dJdx_orb")
        ]
        if any(orbital):
            if any(set(channel) - keys for channel in orbital if channel):
                omitted.append(
                    (
                        "exchange_orb_decomposition.out",
                        "orbital pair support has no corresponding exchange pair",
                    )
                )
            else:
                written.append("exchange_orb_decomposition.out")
        from .io_vampire import _validate_vampire_cell

        try:
            _validate_vampire_cell(self.atoms)
            vampire_cell_reason = None
        except ValueError as error:
            vampire_cell_reason = str(error)
        for target in ("Multibinit", "TomASD", "Vampire", "ESPInS"):
            reason = None
            if invalid_spin:
                reason = "magnetic reference moments are missing or zero"
            elif unsupported:
                reason = "solver does not represent all present interaction fields"
            elif target in {"Multibinit", "TomASD"} and (
                self.damping is None or self.gyro_ratio is None
            ):
                reason = "damping or gyromagnetic ratio is missing"
            elif target == "Multibinit" and self.exchange_Jdict is None:
                reason = "isotropic exchange section is required by the XML reader"
            elif target in {"ESPInS", "Vampire"} and legacy_sia:
                reason = "legacy uniaxial anisotropy is not faithfully represented"
            elif target == "Vampire" and vampire_cell_reason is not None:
                reason = vampire_cell_reason
            elif target == "Multibinit" and permuted_mapping:
                reason = (
                    "Multibinit serialization of a permuted spin mapping is unsupported"
                )
            elif target != "Multibinit" and extra_support:
                reason = "anisotropic pair support is absent from the isotropic channel"
            if reason is None:
                written.append(target)
            else:
                omitted.append((target, reason))
        if any(target in written for target in ("TomASD", "Vampire", "ESPInS")):
            self._site_image_shifts()

        def paths(targets):
            return tuple(
                path
                for target in targets
                for path in _RESULT_TARGET_FILES.get(target, (target,))
            )

        return ResultsPlan(
            tuple(written),
            tuple(omitted),
            paths(written),
            paths(target for target, _ in omitted),
        )

    def write_all(self, path="TB2J_results"):
        plan = self.results_plan()
        from copy import copy

        # Keep the native pickle and the caller's derived state unchanged.
        self.write_pickle(path=path)
        model = copy(self)
        if model.spinat is not None:
            model.spinat = np.asarray(model.spinat, dtype=float)
        model._build_Rlist()
        model._build_ind_atoms()
        model.distance_dict = dict(self.distance_dict or {})
        keys = set().union(
            *(
                set(channel or {})
                for channel in (self.exchange_Jdict, self.dmi_ddict, self.Jani_dict)
            )
        )
        for key in keys - model.distance_dict.keys():
            model.distance_dict[key] = model._pair_geometry(key)
        model.atoms.write(os.path.join(path, "structure.vasp"), vasp5=True)
        model.write_txt(path=path)
        if "exchange_orb_decomposition.out" in plan.written:
            model.write_txt(
                path=path,
                fname="exchange_orb_decomposition.out",
                write_orb_decomposition=True,
            )
        for target, writer in (
            ("Multibinit", model.write_multibinit),
            ("TomASD", model.write_tom_format),
            ("Vampire", model.write_vampire),
            ("ESPInS", model.write_espins),
        ):
            if target in plan.written:
                writer(path=os.path.join(path, target))
        model.plot_all(savefile=os.path.join(path, "JvsR.pdf"))
        return plan

    def write_txt(self, *args, **kwargs):
        from TB2J.io_exchange.io_txt import write_txt

        write_txt(self, *args, **kwargs)

    def write_multibinit(self, path):
        from TB2J.io_exchange.io_multibinit import write_multibinit

        write_multibinit(self, path=path)

    def write_Jq(self, kmesh, path, gamma=True, output_fname="EigenJq.txt", **kwargs):
        m = SpinModel(fname=os.path.join(path, "Multibinit", "exchange.xml"))
        m.set_ham(**kwargs)
        kpts = monkhorst_pack(kmesh, gamma_center=gamma)

        evals, evecs = m.ham.solve_k(kpts, Jq=True)
        with open(os.path.join(path, output_fname), "w") as myfile:
            myfile.write("=" * 60)
            myfile.write("\n")
            myfile.write("Generated by TB2J %s.\n" % (__version__))
            myfile.write("=" * 60 + "\n")
            myfile.write(
                "The spin ground state is estimated by calculating\n the eigenvalues and eigen vectors of J(q):\n"
            )
            write_Jq_info(self, kpts, evals, evecs, myfile, special_kpoints={})

    def model(self, path):
        m = SpinModel(fname=os.path.join(path, "Multibinit", "exchange.xml"))
        return m

    def _site_image_shifts(self):
        raw = self.atoms.get_scaled_positions(wrap=False)
        wrapped = self.atoms.get_scaled_positions(wrap=True)
        shifts = np.rint(raw - wrapped).astype(int)
        if not np.allclose(raw - wrapped, shifts, rtol=0, atol=1e-8):
            raise ValueError("wrapped site coordinates have non-integer image shifts")
        return shifts

    def _wrapped_translation(self, R, i, j, shifts):
        # MathDoc: tb2j/spacegroup-exchange-symmetrization#site_frame_wrapped_translation
        return np.asarray(R, dtype=int) - shifts[self.iatom(i)] + shifts[self.iatom(j)]

    def _pair_geometry(self, key):
        if self.distance_dict is not None and key in self.distance_dict:
            return self.distance_dict[key]
        R, i, j = key
        # Same fixed raw-frame bond as gen_distance_dict.
        vector = (
            self.atoms.positions[self.ind_atoms[j]]
            + np.dot(R, self.atoms.cell.array)
            - self.atoms.positions[self.ind_atoms[i]]
        )
        return vector, np.linalg.norm(vector)

    def plot_JvsR(
        self,
        ax=None,
        color="blue",
        marker="o",
        fname=None,
        show=False,
        by_species=False,
        **kwargs,
    ):
        if ax is None:
            fig, ax = plt.subplots()
        if by_species:
            groups = {}
            for key, val in self.exchange_Jdict.items():
                R, i, j = key
                idx_i = self.ind_atoms[i]
                idx_j = self.ind_atoms[j]
                spec_i = self.atoms[idx_i].symbol
                spec_j = self.atoms[idx_j].symbol
                pair = tuple(sorted([spec_i, spec_j]))
                pair_name = "-".join(pair)
                if pair_name not in groups:
                    groups[pair_name] = {"ds": [], "Js": []}
                d = self._pair_geometry(key)[1]
                groups[pair_name]["ds"].append(d)
                groups[pair_name]["Js"].append(val * 1e3)

            for pair_name, data in groups.items():
                ax.scatter(
                    data["ds"], data["Js"], marker=marker, label=pair_name, **kwargs
                )
            ax.legend()
        else:
            ds = []
            Js = []
            for key, val in self.exchange_Jdict.items():
                d = self._pair_geometry(key)[1]
                ds.append(d)
                Js.append(val * 1e3)
            ax.scatter(ds, Js, marker=marker, color=color, **kwargs)

        ax.axhline(color="gray")
        ax.set_xlabel(r"Distance ($\AA$)")
        ax.set_ylabel("J (meV)")
        if fname is not None:
            plt.savefig(fname)
        if show:
            plt.show()
        return ax

    def plot_DvsR(self, ax=None, fname=None, show=False, by_species=False):
        if ax is None:
            fig, ax = plt.subplots()
        if by_species:
            groups = {}
            for key, val in self.dmi_ddict.items():
                R, i, j = key
                idx_i = self.ind_atoms[i]
                idx_j = self.ind_atoms[j]
                spec_i = self.atoms[idx_i].symbol
                spec_j = self.atoms[idx_j].symbol
                pair = tuple(sorted([spec_i, spec_j]))
                pair_name = "-".join(pair)
                if pair_name not in groups:
                    groups[pair_name] = {"ds": [], "Ds": []}
                d = self._pair_geometry(key)[1]
                groups[pair_name]["ds"].append(d)
                groups[pair_name]["Ds"].append(val * 1e3)

            markers = ["s", "o", "D", "v", "^", "<", ">", "p", "*", "h", "H"]
            for idx, (pair_name, data) in enumerate(groups.items()):
                Ds = np.array(data["Ds"])
                marker = markers[idx % len(markers)]
                ax.scatter(
                    data["ds"],
                    Ds[:, 0],
                    marker=marker,
                    color="r",
                    label=f"{pair_name} Dx",
                )
                ax.scatter(
                    data["ds"],
                    Ds[:, 1],
                    marker=marker,
                    color="g",
                    label=f"{pair_name} Dy",
                )
                ax.scatter(
                    data["ds"],
                    Ds[:, 2],
                    marker=marker,
                    color="b",
                    label=f"{pair_name} Dz",
                )
            ax.legend(ncol=3, fontsize="small")
        else:
            ds = []
            Ds = []
            for key, val in self.dmi_ddict.items():
                d = self._pair_geometry(key)[1]
                ds.append(d)
                Ds.append(val * 1e3)
            Ds = np.array(Ds)
            ax.scatter(ds, Ds[:, 0], marker="s", color="r", label="Dx")
            ax.scatter(
                ds, Ds[:, 1], marker="o", edgecolors="g", facecolors="none", label="Dy"
            )
            ax.scatter(
                ds, Ds[:, 2], marker="D", edgecolors="b", facecolors="none", label="Dz"
            )
            ax.legend(loc=1)
        ax.axhline(color="gray")
        ax.set_ylabel("D (meV)")
        ax.set_xlabel(r"Distance ($\AA$)")
        if fname is not None:
            plt.savefig(fname)
        if show:
            plt.show()
        return ax

    def plot_JanivsR(self, ax=None, fname=None, show=False, by_species=False):
        if ax is None:
            fig, ax = plt.subplots()
        if by_species:
            groups = {}
            for key, val in self.Jani_dict.items():
                R, i, j = key
                idx_i = self.ind_atoms[i]
                idx_j = self.ind_atoms[j]
                spec_i = self.atoms[idx_i].symbol
                spec_j = self.atoms[idx_j].symbol
                pair = tuple(sorted([spec_i, spec_j]))
                pair_name = "-".join(pair)
                if pair_name not in groups:
                    groups[pair_name] = {"ds": [], "Jani": []}
                d = self._pair_geometry(key)[1]
                groups[pair_name]["ds"].append(d)
                groups[pair_name]["Jani"].append(val * 1e3)

            markers = ["s", "o", "D", "v", "^", "<", ">", "p", "*", "h", "H"]
            s = "xyz"
            for idx, (pair_name, data) in enumerate(groups.items()):
                Jani = np.array(data["Jani"])
                marker = markers[idx % len(markers)]
                # Diagonal
                for i in range(3):
                    ax.scatter(
                        data["ds"],
                        Jani[:, i, i],
                        marker=marker,
                        label=f"{pair_name} J{s[i]}{s[i]}",
                    )
                # Off-diagonal
                for i, j in [(0, 1), (0, 2), (1, 2)]:
                    ax.scatter(
                        data["ds"],
                        Jani[:, i, j],
                        marker=marker,
                        facecolors="none",
                        label=f"{pair_name} J{s[i]}{s[j]}",
                    )
            ax.legend(ncol=3, fontsize="small")
        else:
            ds = []
            Jani = []
            for key, val in self.Jani_dict.items():
                d = self._pair_geometry(key)[1]
                ds.append(d)
                # val = val - np.diag([np.trace(val) / 3] * 3)
                Jani.append(val * 1e3)
            Jani = np.array(Jani)
            s = "xyz"
            for i in range(3):
                ax.scatter(ds, Jani[:, i, i], marker="s", label=f"J{s[i]}{s[i]}")
            c = "rgb"
            for ic, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
                ax.scatter(
                    ds,
                    Jani[:, i, j],
                    edgecolors=c[ic],
                    facecolors="none",
                    label=f"J{s[i]}{s[j]}",
                )
            ax.legend(loc=1, ncol=2)
        ax.axhline(color="gray")
        ax.set_xlabel(r"Distance ($\AA$)")
        ax.set_ylabel("Jani (meV)")
        if fname is not None:
            plt.savefig(fname)
        if show:
            plt.show()
        return ax

    def plot_all(self, title=None, savefile=None, show=False, by_species=False):
        plotters = [
            plotter
            for channel, plotter in (
                (self.exchange_Jdict, self.plot_JvsR),
                (self.dmi_ddict, self.plot_DvsR),
                (self.Jani_dict, self.plot_JanivsR),
            )
            if channel
        ]
        if not plotters:
            raise ValueError("no exchange channels to plot")
        naxis = len(plotters)
        fig, axes = plt.subplots(naxis, 1, sharex=True, figsize=(5, 2.2 * naxis))
        for axis, plotter in zip(np.atleast_1d(axes), plotters):
            plotter(axis, by_species=by_species)

        if title is not None:
            fig.suptitle(title)
        plt.tight_layout()
        plt.subplots_adjust(hspace=0.25, top=0.93)
        if savefile is not None:
            plt.savefig(savefile)
        if show:
            plt.show()
        plt.clf()
        plt.close()
        gc.collect()  # This is to fix the tk error if multiprocess is used.
        return fig, axes

    def write_tom_format(self, path):
        from TB2J.io_exchange.io_tomsasd import write_tom_format

        write_tom_format(self, path=path)

    def write_vampire(self, path):
        from TB2J.io_exchange.io_vampire import write_vampire

        write_vampire(self, path=path)

    def write_uppasd(self, path):
        from TB2J.io_exchange.io_uppasd import write_uppasd

        write_uppasd(self, path=path)

    def write_espins(self, path):
        from TB2J.io_exchange.io_espins import write_espins

        write_espins(self, path=path)


def gen_distance_dict(ind_mag_atoms, atoms, Rlist):
    distance_dict = {}
    ind_matoms = ind_mag_atoms
    for ispin, iatom in enumerate(ind_matoms):
        for jspin, jatom in enumerate(ind_matoms):
            for R in Rlist:
                pos_i = atoms.get_positions()[iatom]
                pos_jR = atoms.get_positions()[jatom] + np.dot(R, atoms.get_cell())
                vec = pos_jR - pos_i
                distance = np.sqrt(np.sum(vec**2))
                distance_dict[(tuple(R), ispin, jspin)] = (vec, distance)
    return distance_dict


def test_spin_io():
    import numpy as np
    from ase import Atoms

    atoms = Atoms(
        "SrMnO3",
        cell=np.eye(3) * 3.8,
        scaled_positions=[
            [0, 0, 0],
            [0.5, 0.5, 0.5],
            [0, 0.5, 0.5],
            [0.5, 0, 0.5],
            [0.5, 0.5, 0],
        ],
    )
    spinat = [[0, 0, x] for x in [0, 3, 0, 0, 0]]
    charges = [2, 4, 5, 5, 5]
    index_spin = [-1, 0, -1, -1, -1]
    Rlist = [[0, 0, 0], [0, 0, 1]]
    ind_mag_atoms = [1]
    distance_dict = gen_distance_dict(ind_mag_atoms, atoms, Rlist)

    R0 = (0, 0, 0)
    R1 = (0, 0, 1)
    exchange_Jdict = {(R0, 0, 0): 1.2, (R1, 0, 0): 1.1}

    sio = SpinIO(
        atoms,
        spinat,
        charges,
        index_spin,
        colinear=True,
        distance_dict=distance_dict,
        exchange_Jdict=exchange_Jdict,
    )

    sio.write_all()


if __name__ == "__main__":
    test_spin_io()
