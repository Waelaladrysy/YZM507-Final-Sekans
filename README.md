# YZM507 Final – Hücre çekirdeklerinden sekans kimliği

Fluo-N2DH-GOWT1 eğitim arşivindeki 01 ve 02 sekanslarında, bir çekirdeğin veya bir karenin hangi sekanstan geldiğini tahmin etmeye çalıştım.
İki segmentasyon yöntemini aynı karelerde karşılaştırdım:

- **A:** vize projemdeki klasik yöntem (CLAHE + adaptive Gaussian eşikleme + delik doldurma + watershed), tek bir değişiklikle
- **B:** sıfırdan eğittiğim U-Net (ders için verilen başlangıç defteri)

Her iki maskeden 24 öznitelik çıkardım (8 yoğunluk, 8 şekil, 8 GLCM doku), geliştirme verisinde Fisher puanı ve Spearman korelasyonuyla seçim yaptım ve en yakın merkez kuralıyla 32 deneyi (her yöntem için D01–D16) çalıştırdım.

## Veri

- Kaynak: https://celltrackingchallenge.net/2d-datasets/ → Fluo-N2DH-GOWT1, eğitim arşivi (`Fluo-N2DH-GOWT1.zip`)
- Sınıflar: sekans 01 → 0, sekans 02 → 1
- Zaman blokları (iki sekansta aynı): test 000–016, doğrulama 022–037, geliştirme 043–091. Tampon kareler (017–021, 038–042) kullanılmadı.
- Ham görüntüler, maskeler ve görüntü içeren çıktılar bu depoda yok.

## Kurulum

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

U-Net eğitimi Google Colab'da yapıldı (PyTorch 2.14.1+cu130, Colab GPU).

## Klasör düzeni

```
05_Final_Projesi/
├── YZM507-Final-Sekans/   bu depo
├── unet_cikti/            U-Net ZIP çıktısı (best_model.pth, binary maskeler) – depoda yok
└── _calisma/              ara dosyalar ve görüntü içeren şekiller – depoda yok
03_Vize_Projesi/data/Fluo-N2DH-GOWT1/   veri
```

## Çalıştırma sırası

1. `UNet_Starter.ipynb` Colab'da: önce `PILOT=True`, sonra `PILOT=False` ile oturum yeniden başlatılıp tüm hücreler. ZIP çıktısı `unet_cikti/` klasörüne açılır.
2. `main.ipynb` baştan sona, temiz bir oturumda:
   - 0–1: envanter, `split.csv`, GT kapsamı, TRA iz kesişimi, vize kareleriyle örtüşme
   - 3: görsel tahmin (sayısal sonuçlardan önce)
   - 4–6: yöntem A, son işlem, segmentasyon ölçütleri, öznitelikler
   - 7–8: öznitelik seçimi ve D01–D16 → ilk commit (test tahminleri)
   - 9: test ölçütleri, kontroller, hata analizi, bonus B2 ve B4 → ikinci commit

Seed: 14927 (öğrenci numarasının son beş hanesi + 2026).

## Commit'ler

- Yapılandırma ve test tahminleri: `c88505a`
- Test ölçütleri: `2493aa3`
- Sonraki commit'ler: U-Net CPU süresi ve Kontrol 3 / B2 eşleştirmesindeki IoU düzeltmesi (tahminler değişmedi)

## Dosyalar

| Dosya | İçerik |
|---|---|
| `split.csv`, `inventory.csv`, `gt_coverage.csv` | Kareler, gruplar, anotasyon bilgisi ve kapsamı |
| `track_overlap.csv`, `vize_overlap.csv` | Bloklar arası TRA iz kesişimi, vize kareleriyle örtüşme |
| `visual_guess.csv` | Görsel tahminlerim |
| `config.json` | Bütün parametreler |
| `a_val_comparison.csv` | Yöntem A: vize ayarı ve değişiklik, doğrulamada |
| `postprocess_check.csv`, `segmentation.csv` | Son işlem kontrolü; kare bazlı segmentasyon, sayım ve süre |
| `cells.csv`, `cells_preprocessing.csv`, `frames.csv`, `feature_na.csv` | Çekirdek ve kare öznitelikleri, eksik değerler |
| `glcm_experiment.csv` | GLCM gri düzey / uzaklık deneyi |
| `selection.csv`, `table2_feature_separation.csv` | Sınıf istatistikleri, Fisher, Cohen d, sıralamalar |
| `predictions.csv`, `metrics.csv` | Bütün tahminler ve metrikler |
| `table1_segmentation.csv`, `table3_classification_test.csv` | Rapordaki tablolar |
| `d15_comparison.csv`, `d12_vs_d16.csv`, `common_frames_AB.csv` | D15, D16 ve ortak kare karşılaştırmaları |
| `control_*.csv`, `gt_matching.csv`, `error_gallery.csv` | Kontrol deneyleri ve hata analizi |
| `bonus_b2_common_nuclei.csv`, `bonus_b4_tracks.csv`, `bonus_b4_unmatched.csv` | Bonus deneyler |
| `figures/` | Görüntü içermeyen grafikler |

`best_model.pth` dosyası özel teslimde paylaşıldı.
