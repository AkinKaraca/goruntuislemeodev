# Hafta 11 Görüntü öznitelikleri

Beş görev aynı 512 × 600 piksel portre üzerinde çalıştırıldı. Betikler görüntüyü gri tonlu okur ve varsayılan sonuçları `sonuclar` klasörüne kaydeder. Örnek portre Matplotlib’in örnek verisindeki Grace Hopper fotoğrafıdır. [Örnek görüntü](ornekler/portre.jpg) · [Matplotlib görüntü örneği](https://matplotlib.org/stable/gallery/images_contours_and_fields/image_demo.html)

## Çalıştırma

Komutları `hafta11` klasöründe çalıştırın.

```powershell
python -m pip install -r requirements.txt
python görev1.py --n 9
python görev2.py
python görev3.py
python görev4.py
python görev5.py
```

Kendi görüntünüzü kullanmak için dosya yolunu betik adından sonra verin. `--cikti` ile çıktı dosyasını seçebilirsiniz. Yerel histogram için `--n` pozitif tek sayı olmalıdır.

```powershell
python görev1.py "ornekler/portre.jpg" --n 15 --cikti "sonuclar/portre_n15.png"
```

## Sonuçların incelenmesi

1. **Yerel parlaklık histogramı.** Her pikselin 9 × 9 komşuluğunda 0–31, 32–63, …, 224–255 aralıkları ayrı ayrı sayılır. Sınırda kenar pikseli tekrarlanır. En yüksek sayı eşitse küçük sele kimliği seçilir. Çıkış değeri `sele × 32` olduğundan görüntü 0 ile 224 arasındaki sekiz seviyeden oluşur. Örnekte ilk sele 157.149 pikselde baskın çıktı. Üniforma büyük koyu bölgeler olarak kaldı ve yüzün gölgelerinde parlaklık basamakları belirginleşti. [Görev 1 çıktısı](sonuclar/görev1.png)
2. **LBP.** Sol üstten saat yönünde sıralanan sekiz komşunun değeri merkez piksele eşit veya daha büyükse ilgili bit 1 olur. Sonuçta her piksel 0–255 arasında bir doku kodu taşır. Bu örnekte 256 farklı kod görüldü. 255 kodu 27.676 kez oluştu ve sekiz karşılaştırmanın da doğru olduğunu gösterdi. Gözlük ve üniformadaki küçük desenler LBP haritasında belirginleşti. [Görev 2 çıktısı](sonuclar/görev2.png)
3. **HOG.** Gradyanlar 8 × 8 piksel hücrelerde 0–180° aralığındaki dokuz yön dilimine biriktirilir. Her pikselin katkısı iki komşu yön dilimine paylaştırılır. Komşu 2 × 2 hücre bloklarının L2-Hys ile normalleştirilmesi bu örnekte 167.832 elemanlı bir vektör verdi. Görseldeki çizgiler hücre histogramındaki gradyanların yönünü ve gücünü gösterir. Güçlü kenarlarda daha çok belirgin çizgi görülür. [Görev 3 çıktısı](sonuclar/görev3.png)
4. **SIFT.** İşaretlerin merkezi anahtar noktanın yerini, çember çapı ölçeğini, iç çizgi ise yönünü gösterir. Gözlük ve üniformadaki yazı gibi ayrıntılarda noktalar toplanır. Örnek çıktıda 350 anahtar nokta ve her nokta için 128 elemanlı bir tanımlayıcı var. [Görev 4 çıktısı](sonuclar/görev4.png)
5. **ORB.** Köşe ve ayrıntıların üzerinde konum ve yön bilgisi işaretlenir. Görselde üst üste binmeyi azaltmak için işaretlerin çapı ölçülen boyutun %30’u olarak çizildi. SIFT ile ORB’nin bulduğu noktalar aynı görüntüde kısmen örtüşür. Örnek çıktıda 350 anahtar nokta ve her nokta için 32 baytlık ikili bir tanımlayıcı var. [Görev 5 çıktısı](sonuclar/görev5.png)

Görev 3, 4 ve 5’in sayısal öznitelikleri, çıktı görsellerinin yanında `.npz` biçimindedir. Her dosyada `ozellikler` dizisi bulunur. HOG dosyası blok biçimini ve hücre histogramlarını, SIFT ve ORB dosyaları nokta konumlarını, boyutlarını ve açılarını da içerir.

[Beş çıktının birlikte görünümü](sonuclar/karsilastirma.png) · [Görev 6 araştırma raporu](görev6.md)
