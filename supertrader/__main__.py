from supertrader.cli import main

if __name__ == "__main__":   # guard needed: Windows multiprocessing re-imports this module in every worker
    main()
