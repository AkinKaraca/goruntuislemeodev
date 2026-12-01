# SAD, SSD ve ZNCC blok maliyetleri

Tsukuba 1. ve 3. görünümlerinde her yöntem aynı 9×9 blokları ve 0–31 piksel disparity aralığını kullandı. Her aday disparity için iki blok aynı satırda karşılaştırıldı. En düşük maliyeti veren aday seçildi. SAD ve SSD, toplamı bloktaki piksel sayısına bölerek kullanır. Bu sabit ölçek adayların sıralamasını değiştirmez. ZNCC benzerliği `1 − ZNCC` biçiminde maliyete çevrildi. [Görsel karşılaştırma](sonuclar/görev3.png)

| Yöntem | Hesap | Avantaj | Dezavantaj |
| --- | --- | --- | --- |
| **SAD** | Piksel farklarının mutlak değerlerinin ortalaması | Basit hesaplanır. Tek bir büyük fark, SSD’deki gibi karesel ağırlık kazanmaz. | Aydınlatma farkı ve tekrarlayan dokular yanlış eşleşme oluşturabilir. |
| **SSD** | Piksel farklarının karelerinin ortalaması | Büyük farkları daha güçlü cezalandırır. Parlaklığı tutarlı ve temiz blokları ayırt etmekte kullanılabilir. | Uç değerler ve aydınlatma farkları maliyeti hızlı büyütür. |
| **ZNCC** | Ortalaması çıkarılan blokların normlanmış korelasyonu | Doyma ve kırpma olmadığı sürece blok parlaklığına eklenen sabitten ve pozitif kontrast ölçeğinden etkilenmez. | Ortalama, varyans ve kovaryans hesabı gerekir. Sabit blokta varyans sıfırdır ve ZNCC tanımsızdır. |

[Radyometrik farklarda stereo maliyetlerinin karşılaştırılması](https://elib.dlr.de/53001/1/Hirschm%C3%BCllerStereoMatchingCvpr07.pdf)

Hata, üç yöntemin de sonuç verdiği **82.511 ortak referans pikselinde** ölçüldü. Kapsama, geçerli referans alanının yüzdesidir. Tablodaki süreler tek OpenCV iş parçacığıyla, bir ısınma çalıştırmasından sonraki beş ölçümün ortancasıdır. Dosya okuma ve çizim ölçüm dışında tutuldu. [Ölçüm tablosu](sonuclar/görev3_olcumler.csv)

| Yöntem | Ortanca süre (ms) | Kapsama | MAE (px) | RMSE (px) | 1 px’den büyük hata |
| --- | ---: | ---: | ---: | ---: | ---: |
| SAD | 46,296 | %99,95 | 1,152 | 3,075 | %17,41 |
| SSD | 45,401 | %99,95 | 1,294 | 3,350 | %18,69 |
| ZNCC | 347,923 | %99,95 | 1,446 | 3,838 | %18,06 |

Bu görüntü çiftinde SAD, üç hata ölçüsünde de en düşük değeri verdi. ZNCC’nin parlaklık ve kontrast değişimlerine dayanıklılık avantajı, bu örnekte en düşük eşleştirme hatasına dönüşmedi.
