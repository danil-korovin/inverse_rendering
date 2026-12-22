import argparse
from pathlib import Path
from experiment import run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--dataset', choices=('all','gray','digits','pairs'), default='all')
    args=parser.parse_args()

    from visuals import render_results

    datasets=('gray','digits','pairs') if args.dataset=='all' else (args.dataset,)
    
    for name in datasets:
        run(name, args.epochs, args.output/name)
        render_results(args.output/name, name)


if __name__=='__main__':
    main()
