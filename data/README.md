# Dataset

The data is not stored in this repo. Download the [Adult dataset](https://archive.ics.uci.edu/dataset/2/adult) (CC BY 4.0, DOI 10.24432/C5XW20) from the UCI Machine Learning Repository, unzip it and copy these two files here:

- `adult.data` (32,561 rows)
- `adult.test` (16,281 rows)

Copy them unchanged, without re-saving them in Excel. The script skips the first line of `adult.test`, removes the trailing dot from its labels (`>50K.`) and ignores blank lines.
