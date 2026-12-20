import json
import subprocess
import sys
from datetime import date
from pathlib import Path

from ledgerai.dataset import Dataset
from ledgerai.pipeline import BaselineRouter

ROOT = Path(__file__).resolve().parents[1]

ORDERS_CSV = """\
Mã đơn,Ngày,Khách hàng,Tổng tiền,Trạng thái
ORD1,1/1/2026,Khách lẻ,"300,000",Xong
ORD2,2/1/2026,Khách lẻ,"200,000",Xong
ORD3,3/1/2026,Khách lẻ,"99,000",Hủy
ORD4,4/2/2026,Khách lẻ,"50,000",Xong
"""

LINES_CSV = """\
Mã đơn,Sản phẩm,Số lượng,Đơn giá
ORD1,Sản phẩm A,3,"100,000"
ORD1,Sản phẩm B,1,"100,000"
ORD2,Sản phẩm B,1,"100,000"
ORD2,Sản phẩm C,1,"50,000"
ORD2,Sản phẩm D,1,"50,000"
ORD3,Sản phẩm D,1,"99,000"
ORD4,Sản phẩm C,1,"50,000"
"""

PRODUCTS_CSV = """\
Mã SP,Tên SP,Nhóm hàng
SPA,Sản phẩm A,Đồ uống
SPB,Sản phẩm B,Đồ ăn
SPC,Sản phẩm C,Đồ uống
SPD,Sản phẩm D,Đồ ăn
"""


def _business(tmp_path: Path) -> Path:
    biz = tmp_path / "biz_900"
    biz.mkdir()
    (biz / "don_hang.csv").write_text(ORDERS_CSV, encoding="utf-8")
    (biz / "chi_tiet.csv").write_text(LINES_CSV, encoding="utf-8")
    (biz / "san_pham.csv").write_text(PRODUCTS_CSV, encoding="utf-8")
    return biz


def test_dataset_and_router_end_to_end(tmp_path):
    ds = Dataset.load(_business(tmp_path))
    assert len(ds.orders) == 4
    assert len(ds.lines) == 7
    assert len(ds.products) == 4

    router = BaselineRouter()
    as_of = date(2026, 2, 1)

    revenue = router.answer("Doanh thu tháng 1/2026 là bao nhiêu?", as_of, ds)
    assert (revenue.type, revenue.value) == ("number", 600_000)

    february = router.answer("Doanh thu tháng 2/2026 là bao nhiêu?", as_of, ds)
    assert (february.type, february.value) == ("number", 50_000)

    orders = router.answer("Có bao nhiêu đơn hàng trong tháng 1/2026?", as_of, ds)
    assert (orders.type, orders.value) == ("number", 2)

    top = router.answer("Sản phẩm nào bán chạy nhất tháng 1/2026?", as_of, ds)
    assert (top.type, top.value) == ("string", "Sản phẩm A")


def test_predict_cli_writes_submission(tmp_path):
    data = tmp_path / "input"
    (data / "data").mkdir(parents=True)
    biz = _business(data / "data")
    question = {
        "id": "q1",
        "business_id": biz.name,
        "question": "Doanh thu tháng 1/2026 là bao nhiêu?",
        "as_of_date": "2026-02-01",
    }
    (data / "questions.jsonl").write_text(json.dumps(question) + "\n", encoding="utf-8")
    result = tmp_path / "result"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "predict.py"),
            "--data",
            str(data),
            "--result",
            str(result),
            "--limit",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = [
        json.loads(line)
        for line in (result / "submission.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows == [{"id": "q1", "type": "number", "answer": 600_000}]
    assert (result / "logs" / "q1.json").exists()
