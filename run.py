"""Evaluate the online residual adapter with a frozen iTransformer."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('val', 'test'))
    parser.add_argument('dataset', choices=('ETTh2', 'ETTm1', 'Weather', 'ECL', 'Traffic'))
    parser.add_argument('horizon', type=int, choices=(24, 48, 96))
    parser.add_argument('tag', help='Run name under outputs/')
    args = parser.parse_args()
    if not args.tag.isidentifier():
        parser.error('Use a run name such as trial01 or paper_run.')
    from exp.online import run
    import torch
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.stage, args.dataset, args.horizon, args.tag)


if __name__ == '__main__':
    main()
