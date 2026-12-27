#!/usr/bin/env python3
import argparse
import sys

from TB2J.exchange_params import add_exchange_args_to_parser, parser_argument_to_dict
from TB2J.interfaces import gen_exchange_siesta
from TB2J.versioninfo import print_license


def run_siesta2J():
    print_license()
    parser = argparse.ArgumentParser(
        description="siesta2J: Using magnetic force theorem to calculate exchange parameter J from siesta Hamiltonian"
    )
    # Add siesta specific arguments
    parser.add_argument(
        "--fdf_fname", help="path of the input fdf file", default="./", type=str
    )
    parser.add_argument(
        "--fname",
        default="exchange.xml",
        type=str,
        help="exchange xml file name. default: exchange.xml",
    )
    parser.add_argument(
        "--sparse_hk",
        help="build H(k) and S(k) directly from the sparse SIESTA matrices instead of "
        "the dense real-space H(R) and S(R); saves memory for large cells. Needs a "
        "HamiltonIO version with SislParser(sparse=...) and H/S input. Default: False",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--split_soc",
        help="whether the SOC part of the Hamiltonian can be read from the output of siesta. Default: False",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--input-mode",
        choices=("hs", "wfsx"),
        default="hs",
        help="ordinary H/S (default) or complete WFSX states",
    )
    parser.add_argument(
        "--wfsx-file", help="complete SIESTA WFSX file, without band filters"
    )
    parser.add_argument("--wfsx-metadata", help="explicit user-authored metadata JSON")

    # Add common exchange arguments
    parser = add_exchange_args_to_parser(parser)
    # Ordinary dispatch ignores this option; distinguish explicit WFSX MAE requests.
    parser.set_defaults(mae_angles=None)

    args = parser.parse_args()

    if args.elements is None:
        print("Please input the magnetic elements, e.g. --elements Fe Ni")
        sys.exit()
    if args.input_mode == "wfsx":
        params = parser_argument_to_dict(args)
        params.update(
            read_H_soc=args.split_soc, ibz=args.ibz, mae_angles=args.mae_angles
        )
        gen_exchange_siesta(
            input_mode="wfsx",
            sparse_hk=args.sparse_hk,
            wfsx_file=args.wfsx_file,
            wfsx_metadata=args.wfsx_metadata,
            **params,
        )
        return

    # include_orbs = {}
    # for element in args.elements:
    #    if "_" in element:
    #        elem = element.split("_")[0]
    #        orb = element.split("_")[1:]
    #        include_orbs[elem] = orb
    #    else:
    #        include_orbs[element] = None

    index_magnetic_atoms = args.index_magnetic_atoms
    if index_magnetic_atoms is not None:
        index_magnetic_atoms = [i - 1 for i in index_magnetic_atoms]

    gen_exchange_siesta(
        fdf_fname=args.fdf_fname,
        input_mode=args.input_mode,
        wfsx_file=args.wfsx_file,
        wfsx_metadata=args.wfsx_metadata,
        kmesh=args.kmesh,
        # magnetic_elements=list(include_orbs.keys()),
        # include_orbs=include_orbs,
        magnetic_elements=args.elements,
        include_orbs={},
        Rcut=args.rcut,
        emin=args.emin,
        emax=args.emax,
        nz=args.nz,
        eigen_emax=args.eigen_emax,
        description=args.description,
        output_path=args.output_path,
        use_cache=args.use_cache,
        nproc=args.np,
        exclude_orbs=args.exclude_orbs,
        orb_decomposition=args.orb_decomposition,
        read_H_soc=args.split_soc,
        sparse_hk=args.sparse_hk,
        orth=args.orth,
        index_magnetic_atoms=index_magnetic_atoms,
        use_gpu=args.use_gpu,
        vectorize_energy=args.vectorize_energy,
        e_batch_size=args.e_batch_size,
    )


if __name__ == "__main__":
    run_siesta2J()
