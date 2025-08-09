install.packages(c("MALDIquant", "MALDIquantForeign",
"sda", "crossval", "devtools", "fastmap"), repos = "https://cran.r-project.org")
library("devtools")
# install.packages("./MALDIquantExamples-master", type = "source", repos = NULL)
## the main MALDIquant package
library("MALDIquant")
## the import/export routines for MALDIquant
library("MALDIquantForeign")
## example data
library("MALDIquantExamples")
print("执行中……")
file_names <- list.files(path = "data", pattern = "\\.txt$", full.names = TRUE)

# 创建一个空列表，用于存储数据
spectra <- vector("list", length(file_names))

# 循环读取每个txt文件并存储数据
for (i in seq_along(file_names)) {
    # 读取txt文件
    data <- read.table(file_names[i])
    
    # 创建Spectrum对象
    spectrum <- new("MassSpectrum", mass = data$V1, intensity = data$V2)
    
    # 将对象添加到列表中
    spectra[[i]] <- spectrum
}
spectra.info <- read.csv("spectra_info.csv")
spectra <- trim(spectra)
spectra <- transformIntensity(spectra, method="sqrt")
spectra <- smoothIntensity(spectra, method="SavitzkyGolay",
halfWindowSize=20)
baseline <- estimateBaseline(spectra[[1]], method="SNIP",
iterations=150)
spectra <- removeBaseline(spectra, method="SNIP",
iterations=150)
spectra <- calibrateIntensity(spectra, method="TIC")
spectra <- alignSpectra(spectra)
peaks <- detectPeaks(spectra, SNR=2, halfWindowSize=20)
peaks <- binPeaks(peaks)
peaks <- filterPeaks(peaks, minFrequency=rep(0.5, 2),
labels=spectra.info$health,
mergeWhitelists=TRUE)
print(rep(0.5, length(unique(spectra.info$health))))
featureMatrix <- intensityMatrix(peaks, spectra)
write.csv(featureMatrix, file = "output123.csv", row.names = FALSE)