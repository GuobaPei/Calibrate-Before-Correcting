# Spectral response asset

`IFMSR_P_N_V2_31x3.npy` is the `P` variable from the public IFMSR
`P_N_V2.mat`, transposed from `3 x 31` to the evaluator's `31 x 3`
convention.  The original primary-source file is available at:

`https://github.com/qianngli/IFMSR/blob/master/P_N_V2.mat`

The response is non-negative and each MSI-channel column sums to one.  The
LSO release describes its CAVE/Harvard RGB observations as Nikon D700
projections.  With the release's 16-bit HSI and 8-bit RGB grids, this matrix
reproduces sampled HDF5 values at 99.949%--99.999% under

`RGB = round((round(GT * 65535) @ P.T) / 256) / 255`;

all sampled disagreements are at most one 8-bit level.  Because the original
HDF5 builder was not released, we call it the canonical released-data
response rather than claiming formally proven bit-exact provenance.  The
benchmark configs load it explicitly; the synthetic Gaussian response in
`src/spectral.py` is retained only for self-tests and user-created data.
