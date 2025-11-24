#############################
## Auxiliary functions
#############################
import argparse


def parse_args(data_type):
    # Retrieve the arguments
    if data_type == "bool":
        parser = argparse.ArgumentParser(description="NN-LFIT algorithm on boolean networks")
        parser.add_argument(
            "--benchmarks",
            help="Names of the benchmarks. Pick from {mammalian,fission,budding}. (default: mammalian)",
            default=["mammalian"],
            nargs="+",
            type=str,
        )
        parser.add_argument(
            "--net_sizes",
            help="Network sizes. 0 for normal size, -int for every size, +int for any size (default: 0)",
            default=[0],
            nargs="+",
            type=int,
        )
        parser.add_argument(
            "--train_sizes",
            help="Train set sizes ratio over all data. (default: 0.1)",
            default=[0.1],
            nargs="+",
            type=float,
        )
        parser.add_argument(
            "--n_runs",
            help="Number of independant runs to mean the results on. (default: 1)",
            default=1,
            type=int,
        )
        parser.add_argument(
            "--black_box",
            help="Blackbox analysis. False:0/True:1 (default: 0)",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--primer_solver",
            help="SAT solver to use inside python-sat Primer (default: mcb)",
            default="mcb",
            type=str,
        )
        parser.add_argument(
            "--primer_unsorted",
            help="Use unsorted (LBX-like) hitting set enumeration in Primer. False:0/True:1 (default: 0)",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--primer_trim",
            help="How many times to trim unsatisfiable cores in Primer (default: 0)",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--primer_minz",
            help="Enable heuristic core minimization in Primer. False:0/True:1 (default: 0)",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--primer_adapt",
            help="Enable MX sat adaptation in Primer MaxSAT mode. False:0/True:1 (default: 0)",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--primer_dcalls",
            help="Apply clause D calls (unsorted mode only). False:0/True:1 (default: 0)",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--primer_search",
            help="Dual prime minimization strategy: lin or bin (default: lin)",
            default="lin",
            type=str,
        )
    elif data_type == "dream4":
        parser = argparse.ArgumentParser(description="NN-LFIT algorithm on dream4 challenge")
        parser.add_argument(
            "--net_ids",
            help="Dream 4 network ids. Pick from {1,2,3,4,5}. (default: 1)",
            default=[1],
            nargs="+",
            type=int,
        )
        parser.add_argument(
            "--is_size",
            help="Dream 4 network size. Pick from {10,100}. (default: 100)",
            default=100,
            type=int,
        )
        parser.add_argument(
            "--train_size",
            help="Train set size ratio over all data. (default: 1.0)",
            default=1.0,
            type=float,
        )
        parser.add_argument(
            "--dual_knock_out",
            help="Dual knock out. False:0/True:1 (default: 0)",
            default=0,
            type=int,
        )

    parser.add_argument(
        "--comb_steps",
        help="First NN-LFIT steps to be run on combined variables. Pick from {initialized,constructed,pruned}. Add a + after the step name to plot this specific step in the results. (default: initialized+)",
        default=["initialized+"],
        nargs="+",
        type=str,
    )
    parser.add_argument(
        "--split_steps",
        help="Second NN-LFIT steps to be run on split variables. Pick from {initialized,constructed,pruned}. Add a + after the step name to plot this specific step in the results. (default: )",
        default=[],
        nargs="+",
        type=str,
    )

    parser.add_argument("--verbose", help="Degree of verbose. (default: 1)", default=1, type=int)
    parser.add_argument(
        "--profile",
        help="Write cProfile stats to the given filename.",
        default="",
        type=str,
    )
    parser.add_argument(
        "--name",
        help="Folder name to store results in. (default: fold)",
        default="fold",
        type=str,
    )

    args = parser.parse_args()
    return args


#############################
