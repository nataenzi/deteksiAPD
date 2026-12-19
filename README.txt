SAFEVISION — PPE / CONSTRUCTION SAFETY DETECTION

Eksperimen: YOLOv8n vs YOLOv8s
Model selection: validation mAP50-95
Dataset: Construction Site Safety Image Dataset Roboflow (CC BY 4.0)

Isi utama:
- app.py
- best_model.pt
- model_info.json
- requirements.txt
- tabel audit dan hasil eksperimen

Cara menjalankan:
1. Gunakan Python 3.10-3.12.
2. Buka terminal pada folder ini.
3. Jalankan: pip install -r requirements.txt
4. Jalankan: streamlit run app.py

Catatan:
- Kelas NO-* adalah indikator visual, bukan keputusan keselamatan final.
- Test set hanya digunakan setelah model dikunci dari validation.
- Gunakan seluruh file dari ZIP run yang sama agar class map dan metadata konsisten.
- Untuk penelitian/publikasi, gunakan beberapa seed dan laporkan mean ± std.
