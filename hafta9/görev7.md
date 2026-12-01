# Kırmızı halkalı trafik işareti tespiti

Görüntü OpenCV ile okunur ve kırmızı adaylar iki renk uzayında aranır. HSV’de 8 bit ton ölçeğinin kırmızıya denk gelen iki ucu alınır ve düşük doygunluklu bölgeler elenir. YCbCr’de kırmızı renk farkı `Cr` ve `Cr − Cb` kullanılır. İki maskenin kesişimi Hough aramasına aday bölgeleri verir. Algoritma, bulunan çember çevresinde kırmızı desteğini ve radyal kenar yönünü kontrol ederek kırmızı üçgenleri ve sekizgenleri ayırmaya çalışır. [OpenCV Hough çember belgeleri](https://docs.opencv.org/4.x/d4/d70/tutorial_hough_circle.html)

Eğik açıdan görülen kırmızı halkalar görüntüde elips biçimini alabilir. Böyle adaylar için kırmızı konturun çevresinden bir elips uydurulur. Bölge dairesel biçime dönüştürülüp Hough ve çevre doğrulaması o uzayda çalıştırılır. Bulunan sınır özgün koordinatlara elips olarak geri taşınır. CSV’de merkez, iki yarıçap, açı ve destek puanı verilir. Destek puanı geometrik ve renkli kanıta dayanır. [Uygulama](görev7.py) · [Görsel karşılaştırma](sonuclar/görev7.png)

## Kaggle üzerinde deneme

Örnek testte 12 ülke ve sınıf grubunun alfabetik ilk JPEG’i kullanıldı. Aranan özellik görüntü üzerinde gözle etiketlendi. Dört kırmızı halkalı görüntünün dördü tespit edildi. Kalan sekiz görüntüde çember işaretlenmedi. Örneğin bazı dosyaların sınıf adı hız sınırı olsa da görüntüde kırmızı halka bulunmadığından doğrulamada görsel etiket esas alındı. [Örneklerin arşiv yolları ve etiketleri](ornekler/trafik/kaynak_ornekler.csv) · [Örnek tespitleri](sonuclar/görev7_tespitler.csv)

Arşivdeki 2.613 JPEG’in tamamı tarandı. Betik 760 görüntüde toplam 1.071 çember veya elips adayı işaretledi. Veri kümesinin sınıf ve ülke etiketleri kırmızı halkanın görünürlüğünü veya konumunu belirtmediği için bu sayılar tespit çıktısıdır. Başarım karşılaştırması gözle incelenen 12 örneğe aittir. [Tam arşiv tespitleri](sonuclar/görev7_tum_veri_tespitler.csv)

Girdi örnekleri, Kaggle’da `tabishalam0` tarafından yayımlanan *Traffic Signs Dataset: Germany, UK, USA*, sürüm 1 arşivinden özgün JPEG dosyalarıdır. Kaggle kaydında CC BY 4.0 lisansı belirtilir. Uygulama görselleri, bu girdilere renk maskeleri ve tespit işaretleri eklenerek hazırlandı. [Kaggle veri kümesi](https://www.kaggle.com/datasets/tabishalam0/traffic-signs-dataset-germany-uk-usa) · [CC BY 4.0 lisansı](https://creativecommons.org/licenses/by/4.0/)

```powershell
python "görev7.py"
python "görev7.py" "C:\veri\dataset"
```
