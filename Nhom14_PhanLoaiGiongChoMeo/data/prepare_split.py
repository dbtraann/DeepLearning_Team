"""Chia tập trainval thành train (80%) và validation (20%), phân tầng theo lớp, seed 42.

- Bỏ các ảnh trong results/anh_trung_can_loai.csv (kết quả mục 9.4 của notebook EDA) trước khi chia.
- Tập test giữ nguyên theo file test.txt của bộ dữ liệu, chỉ dùng để đánh giá cuối cùng.
- Kết quả ghi ra data/splits/train.csv, val.csv, test.csv (cột: file, label, class).

Chạy:  python -m data.prepare_split
"""
import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent          # thư mục đề tài
PET = ROOT / 'data' / 'raw' / 'oxford-iiit-pet'
SPLIT_DIR = ROOT / 'data' / 'splits'
SPLIT_SEED = 42
VAL_RATIO = 0.2


def doc_danh_sach(ten_file):
    """Đọc trainval.txt / test.txt. Mỗi dòng: <tên ảnh> <class_id 1..37> <loài> <breed_id>."""
    rows = []
    with open(PET / 'annotations' / ten_file) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            name, class_id, *_ = line.split()
            rows.append({'file': name + '.jpg', 'label': int(class_id) - 1})
    return pd.DataFrame(rows)


def ten_lop(df):
    """Tên giống lấy từ tên file, ví dụ 'american_pit_bull_terrier_12.jpg' -> 'American Pit Bull Terrier'
    (cùng cách đặt tên với torchvision)."""
    names = {}
    for f, lb in zip(df['file'], df['label']):
        if lb not in names:
            raw = f.rsplit('_', 1)[0]
            names[lb] = ' '.join(w.title() for w in raw.split('_'))
    return [names[i] for i in range(len(names))]


def main():
    trainval = doc_danh_sach('trainval.txt')
    test = doc_danh_sach('test.txt')
    classes = ten_lop(pd.concat([trainval, test]))
    print('trainval:', len(trainval), '| test:', len(test), '| số lớp:', len(classes))

    file_loai = ROOT / 'results' / 'anh_trung_can_loai.csv'
    if file_loai.exists():
        loai = set(pd.read_csv(file_loai)['file'])
        truoc = len(trainval)
        trainval = trainval[~trainval['file'].isin(loai)].reset_index(drop=True)
        print(f'Đã loại {truoc - len(trainval)} ảnh trùng khỏi trainval -> còn {len(trainval)} ảnh')
    else:
        print('CHÚ Ý: chưa có results/anh_trung_can_loai.csv (chạy notebook EDA mục 9 trước) -> không loại ảnh trùng')

    train, val = train_test_split(trainval, test_size=VAL_RATIO, stratify=trainval['label'],
                                  random_state=SPLIT_SEED)
    os.makedirs(SPLIT_DIR, exist_ok=True)
    for name, df in [('train', train), ('val', val), ('test', test)]:
        df = df.sort_values('file').reset_index(drop=True)
        df['class'] = df['label'].map(lambda i: classes[i])
        df.to_csv(SPLIT_DIR / f'{name}.csv', index=False)
        so_anh = df['label'].value_counts()
        print(f'{name:5s}: {len(df):5d} ảnh | mỗi lớp {so_anh.min()}-{so_anh.max()} ảnh')

    # kiểm tra không có ảnh nào nằm ở 2 tập
    s_tr, s_va, s_te = (set(pd.read_csv(SPLIT_DIR / f'{n}.csv')['file']) for n in ('train', 'val', 'test'))
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), 'Có ảnh bị trùng giữa các tập!'
    print('Không có ảnh nào xuất hiện ở 2 tập. Đã lưu vào', SPLIT_DIR)


if __name__ == '__main__':
    main()
