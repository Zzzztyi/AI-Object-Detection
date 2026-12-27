"""Download the two Open Images V5 test-set eraser examples used by the probe."""
from pathlib import Path
import pandas as pd
from prepare_dataset import download_file, valid_jpeg

def main():
    root=Path("dataset/eraser_test")
    (root/"images").mkdir(parents=True,exist_ok=True)
    # Official Open Images V5 test box metadata, class /m/02fh7f (Eraser).
    rows=[
        ("009c6ebee7e06d25","Eraser",.2265625,.34791666,.509375,.7291667),
        ("dc0612340a2f2b06","Eraser",.16143498,.13755459,.7772795,.8122271)
    ]
    for i,*_ in rows:
        if not download_file(f"https://open-images-dataset.s3.amazonaws.com/test/{i}.jpg",
                             root/"images"/f"{i}.jpg",valid_jpeg):
            raise RuntimeError(f"Could not download {i}")
    pd.DataFrame(rows,columns=["ImageID","Object","XMin","YMin","XMax","YMax"]).to_csv(root/"ground_truth.csv",index=False)
if __name__=="__main__":
    main()
