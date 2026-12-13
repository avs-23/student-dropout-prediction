# Data

The notebook expects the dataset at `data/student_dropout.csv`.

**Source:** "Predict students' dropout and academic success", UCI Machine Learning Repository.
https://doi.org/10.24432/C5MC89

Realinho, V., Vieira Martins, M., Machado, J. & Baptista, L. (2021). Licensed CC BY 4.0.

## Which copy I used
My copy has 35 columns, 4,424 students and three outcomes (Dropout, Enrolled, Graduate). It does **not** have the two admission-grade columns that the UCI download has. If you download the file from UCI instead, those columns will be included and the numbers in the README will shift a little.

## Setup
The copy I used is already in this folder as `student_dropout.csv`, so there is nothing to download. If you want to use a different copy, save it under that name or set `DATA_PATH`.

The notebook works out whether the file uses `;` or `,` as a separator by itself. If your file lives somewhere else, set the `DATA_PATH` environment variable instead of moving it.
