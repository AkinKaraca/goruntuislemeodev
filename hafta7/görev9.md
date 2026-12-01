# Ters DFT ve görüntü benzerliği ölçütleri

Gürültülü görüntünün 2B DFT katsayılarına doğrudan ters DFT uygulandığında başlangıçtaki gürültülü görüntü geri gelir. Bu deneyde piksel değerlerini tekrar 8 bite yuvarlayınca doğrudan yeniden üretilen diziler kendi gürültülü girdileriyle birebir eşleşti. Temiz görüntüye yaklaşmak için önce spektruma Gauss biçimli bir alçak geçiren maske uygulandı. Her iki girdi için de σ = 0,18 çevrim/piksel kullanıldı. [Yeniden üretilen görüntüler](sonuclar/görev9.png)

| Gürültü | Doğrudan ters DFT ZNCC | Filtre ve ters DFT sonrası ZNCC |
| --- | ---: | ---: |
| Gauss, σ = 22 gri düzey | 0,9549 | 0,9691 |
| Tuz-biber, %10 | 0,7849 | 0,9396 |

ZNCC her görüntüden kendi ortalamasını çıkarır, aynı konumdaki değerleri çarpar ve toplamı iki merkezlenmiş dizinin normlarının çarpımına böler. Skor −1 ile 1 arasındadır. Sabit bir görüntüde norm sıfır olduğu için ölçüt tanımsızdır. Örnekte iki skor da yükseldi. Tuz-biber gürültüsünde iyileşme daha büyüktü, ancak yumuşatma bazı ince ayrıntıları da zayıflattı. [OpenCV normalize merkezli korelasyon formülü](https://docs.opencv.org/4.x/df/dfb/group__imgproc__object.html)

## Ölçütlerin karşılaştırılması

Tek bir piksel çifti için mutlak fark `|a − b|`, karesel fark ise `(a − b)²` ile ölçülebilir. Görüntü düzeyinde bu farklar aynı konumdaki tüm pikseller boyunca birleştirilir. ZNCC ve SSIM birden fazla pikselin değişiminden yararlanır.

| Ölçüt | Avantaj | Sınırlama |
| --- | --- | --- |
| MAE | Ortalama mutlak hatayı gri düzey biriminde verir. Uç farkların etkisi MSE’ye göre daha sınırlıdır. | Hatanın görüntüde nerede olduğunu ve kenar yapısını göstermez. |
| MSE ve RMSE | Büyük farklara daha fazla ağırlık verir. RMSE sonucu yeniden gri düzey birimine getirir. | Birkaç uç hata skoru belirgin etkileyebilir. İkisi de yerel yapıyı doğrudan ölçmez. |
| PSNR | MSE’yi bilinen piksel aralığına göre desibel cinsinden ifade eder. Aynı aralıkta sonuçları kıyaslamak kolaydır. | MSE ile aynı sıralamayı taşır ve piksel aralığı farklıysa doğrudan kıyas dikkat gerektirir. |
| ZNCC | Pozitif sabit kazanç ve her piksele eklenen sabit parlaklık farkından etkilenmeden iki dizinin birlikte değişimini ölçer. | Parlaklık kaymasını veya kontrast ölçeği farkını gizleyebilir. Sabit görüntüde tanımsızdır. |
| SSIM | Yerel pencerelerde parlaklık, kontrast ve yapıyı birlikte değerlendirir. | Pencere ve ölçek ayarları sonucu etkiler. Tek bir piksel için tanımlı bir hata ölçüsü değildir. |

[OpenCV PSNR açıklaması](https://docs.opencv.org/doc/doxygen/html/d5/dc4/tutorial_video_input_psnr_ssim.html) · [Wang ve arkadaşlarının SSIM çalışması](https://eceweb.uwaterloo.ca/~z70wang/publications/ssim.html)
