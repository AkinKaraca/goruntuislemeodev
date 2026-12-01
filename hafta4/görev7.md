# OpenCV Canny süre ve doğruluk karşılaştırması

Çalışma süresi ve doğruluk, ayrı tonlara sahip dört geometrik şeklin bulunduğu aynı 256 × 256 test görüntüsünde ölçüldü. Referans kenarlar, şekil maskelerinin bir piksellik iç çevrelerinden oluşturuldu. Girdi görüntüsüne sabit tohumla standart sapması 9 olan Gauss gürültüsü eklendi. Fotoğraf üzerinde ayrıca görsel bir karşılaştırma yapıldı. [Sentetik test](sonuclar/görev7_dogruluk.png) · [Fotoğraf sonuçları](sonuclar/görev7.png)

Prewitt, Sobel, Laplacian ve OpenCV Canny öncesinde 5×5 Gauss (σ = 1) uygulandı. 7×7 LoG doğrudan girdi üzerinde çalıştı. Prewitt ve Sobel için büyüklük görüntüleri Otsu ile eşiklendi. Laplacian ve LoG sıfır geçişleriyle ikili haritaya dönüştürüldü. OpenCV Canny için düşük eşik 40, yüksek eşik 100, Sobel boyutu 3 ve L2 gradyan seçildi. [OpenCV Canny belgeleri](https://docs.opencv.org/4.x/dd/d1a/group__imgproc__feature.html)

Süreler OpenCV 5.0.0 ile, OpenCV’nin iş parçacığı sayısı 1’e ayarlanarak ölçüldü. Her yöntem için üç ısınma çalıştırmasından sonraki 31 ölçümün medyanı alındı. Ön işleme ve ikili kenar haritasının üretimi süreye dahil edildi. Dosya işlemleri ve metrik hesabı ölçümün dışında tutuldu. Doğruluk için tahmin ve referans pikselleri en yakın kaymalardan başlanarak, en çok 2 piksel Öklid uzaklığıyla ve her piksel en fazla bir kez kullanılarak eşlendi. Kesinlik eşleşmelerin tahminlere, duyarlılık eşleşmelerin referansa oranıdır. F1 bu iki oranın harmonik ortalamasıdır. [Kenar ölçütleri](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/segbench/) · [Ham ölçümler](sonuclar/görev7_olcumler.csv)

| Yöntem | Medyan süre (ms) | Kesinlik | Duyarlılık | F1 |
| --- | ---: | ---: | ---: | ---: |
| Prewitt | 0,8658 | 0,2883 | 0,9449 | 0,4418 |
| Sobel | 0,6195 | 0,2929 | 0,9806 | 0,4511 |
| Laplacian | 0,3016 | 0,1635 | 1,0000 | 0,2810 |
| 7×7 LoG | 1,3708 | 0,3342 | 1,0000 | 0,5009 |
| OpenCV Canny | 0,1353 | 0,7520 | 0,9989 | 0,8581 |

Bu çalıştırmada en yüksek F1 ve en kısa süre OpenCV Canny’de ölçüldü. Süreler algoritmaların burada kullanılan uygulamalarına, F1 değerleri de sentetik görüntüye ve seçilen eşiklere aittir.
