import pandas as pd 
import os 
import matplotlib.pyplot as plt 
import sys 

"""
Usage: python tablechart.py <chart_directory>.csv (eg. bestmodels.csv)

Takes logs from a csv file and writes it into a nice .pdf file in the same directory.
Logs are sorted from best to worst performance   
It looks into /logs by default so you don't have to write the directory logs/{log}.csv 
however if you do want to look and write into another directory 
or in the current directory that isn't "logs" you need to specify it {other_directory}/{log}.csv 
"""

def float_cut(v):
    if isinstance(v, float):
        return f"{v:.2e}" if 0 < abs(v) < 1e-2 else f"{v:.4g}"
    return str(v)


if __name__ == "__main__": 
    if len(sys.argv) < 2: 
        sys.exit("Usage: python tablechart.py <chart_directory>.csv (eg. bestmodels.csv) use ./ for current directory")

    arg = sys.argv[1]
    csv_path = arg if os.path.dirname(arg) else os.path.join("logs", arg)

    if not os.path.isfile(csv_path): 
        sys.exit(f"File not found: {csv_path}") 

    df = pd.read_csv(csv_path)
    df = df.sort_values("best_val_rmse")
    df = df.drop(columns=["checkpoint"], errors="ignore")

    cells = [[float_cut(v) for v in row] for row in df.itertuples(index=False)]

    fig, ax = plt.subplots(figsize=(len(df.columns) * 1.1, 0.35 * len(df) + 1))
    ax.axis("off")

    table = ax.table(cellText=cells, colLabels=list(df.columns), 
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.auto_set_column_width(col=list(range(len(df.columns))))

    # if len(sys.argv[2]) > 2: 
    #     folder, name = os.path.split(csv_path)
    #     pdf_dir = os.path.join(folder, sys.argv[2])
    #     os.makedirs(pdf_dir, exist_ok=True)

    #     file_path = os.path.join(pdf_dir, os.path.splitext(name)[0] + ".pdf")
    #     fig.savefig(file_path, bbox_inches="tight")
    # else: 
    file_path = os.path.splitext(csv_path)[0] + ".pdf"
    fig.savefig(file_path, bbox_inches="tight")
    print(f"Saved {file_path}")


    