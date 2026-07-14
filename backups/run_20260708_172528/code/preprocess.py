import os
import re
import sys
import unicodedata
import json

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

SRC_FILE = "data/DataGoc.csv"
OUT_FILE = "data/data_xu_ly_hoan_chinh.csv"
REPORT_FILE = "data/preprocess_report.json"
TOUR_COL = "ten_tour"
TEXT_COL = "noi_dung_binh_luan"
RAW_COL = "noi_dung_goc"
CLEAN_COL = "noi_dung_xu_ly"
PREPROCESSING_VERSION = "clean_text_4class_sentiment_v3"

ASPECT_LABELS = [
    "nhan_su_dich_vu",
    "lich_trinh_di_chuyen_luu_tru",
    "an_uong_gia_ca",
    "trai_nghiem_diem_den",
]
CX_COLS = {
    "nhan_su_dich_vu": "cx_nhan_su_dich_vu",
    "lich_trinh_di_chuyen_luu_tru": "cx_lich_trinh_di_chuyen_luu_tru",
    "an_uong_gia_ca": "cx_an_uong_gia_ca",
    "trai_nghiem_diem_den": "cx_trai_nghiem_diem_den",
}
OUT_COLS = [TOUR_COL, RAW_COL, CLEAN_COL] + [
    col for aspect in ASPECT_LABELS for col in (aspect, CX_COLS[aspect])
]
SENTIMENT_LABELS = ["tieu_cuc", "trung_lap", "tich_cuc", "rat_tich_cuc"]

EMOJI_MAP = {
    "😍": "rất thích", "🥰": "rất thích", "🤩": "rất thích",
    "❤️": "yêu thích", "❤": "yêu thích", "🤗": "rất vui", "😎": "rất thích",
    "👍": "tốt", "👌": "tốt", "✨": "tuyệt vời", "💯": "rất tốt",
    "⭐": "tốt", "🌟": "tốt", "😊": "hài lòng", "🙂": "hài lòng",
    "😄": "vui", "😁": "vui", "😂": "vui", "😐": "bình thường",
    "🤔": "không rõ", "😕": "không hài lòng", "🙁": "không vui",
    "😞": "buồn", "😔": "buồn", "😢": "buồn", "😭": "thất vọng",
    "😒": "khó chịu", "😤": "bực bội", "👎": "không tốt",
    "😡": "tức giận", "😠": "tức giận", "🤬": "rất tức giận",
    "😱": "sợ hãi", "🤮": "quá tệ",
}
ABBR_MAP = {
    "k": "không", "ko": "không", "kh": "không", "hok": "không", "khong": "không",
    "dc": "được", "đc": "được", "hdv": "hướng dẫn viên", "ks": "khách sạn",
    "nv": "nhân viên", "mn": "mọi người", "ok": "ổn", "oke": "ổn","giở": "dở",
    "bus": "xe buýt", "view": "tầm nhìn", "cf": "cà phê", "cafe": "cà phê",
}

ASPECT_KEYWORDS = {
    "nhan_su_dich_vu": [
        "hướng dẫn viên", "hướng dẫn", "nhân viên", "phục vụ", "hỗ trợ", "tư vấn",
        "thái độ", "tài xế", "lái xe", "người dẫn", "dẫn đoàn", "trưởng đoàn",
        "porter", "người khuân vác", "chăm sóc", "đón tiếp", "liên hệ", "giải thích",
        "dịch vụ", "tổ chức", "công ty", "đơn vị", "điều hành", "đặt tour", "quản lý tour",
    ],
    "lich_trinh_di_chuyen_luu_tru": [
        "lịch trình", "hành trình", "thời gian", "sắp xếp", "kế hoạch", "khởi hành",
        "xuất phát", "kết thúc", "chờ", "chờ đợi", "trễ", "muộn", "đúng giờ", "vội",
        "gấp gáp", "ít thời gian", "đổi lịch", "hủy", "delay", "xe", "xe khách",
        "xe buýt", "ô tô", "limousine", "tàu", "thuyền", "cano", "cáp treo", "máy bay",
        "đưa đón", "đón khách", "trả khách", "di chuyển", "đi lại", "đường đi", "ghế",
        "giường nằm", "bến", "ga", "trạm", "khách sạn", "phòng", "chỗ ở", "lưu trú",
        "homestay", "resort", "nhà nghỉ", "bungalow", "giường", "nệm", "điều hòa",
        "máy lạnh", "phòng tắm", "nhà vệ sinh", "ban công", "ngủ",
    ],
    "an_uong_gia_ca": [
        "ăn", "đồ ăn", "thức ăn", "món ăn", "bữa ăn", "bữa sáng", "bữa trưa",
        "bữa tối", "buffet", "nhà hàng", "quán", "hải sản", "đồ uống", "nước uống",
        "cà phê", "đặc sản", "suất ăn", "ẩm thực", "giá", "giá cả", "tiền",
        "chi phí", "phí", "phụ thu", "phụ phí", "đắt", "rẻ", "đáng tiền",
        "không đáng tiền", "vé", "giá vé", "thanh toán", "hoàn tiền", "đổi vé", "tip", "boa",
    ],
    "trai_nghiem_diem_den": [
        "cảnh", "cảnh đẹp", "phong cảnh", "tầm nhìn", "biển", "núi", "đảo", "hang",
        "vịnh", "thác", "suối", "rừng", "đỉnh", "địa điểm", "điểm đến", "tham quan",
        "check in", "chụp ảnh", "hoạt động", "vệ sinh", "rác", "mùi", "hôi", "ẩm",
        "an toàn", "nguy hiểm", "bảo hộ", "bảo hiểm", "tai nạn", "đông đúc",
        "chen lấn", "ồn ào", "không gian", "thời tiết", "thiên nhiên", "trải nghiệm",
    ],
}
NEGATIVE_PHRASES = [

    "không tốt", "không tốt lắm", "không được tốt", "không được tốt lắm",
    "chưa tốt", "chưa được tốt", "không thực sự tốt", "không thật sự tốt",
    "không hề tốt", "không quá tốt",
    "không đẹp", "không đẹp lắm", "không được đẹp", "không được đẹp lắm",
    "chưa đẹp", "chưa được đẹp", "không thực sự đẹp", "không thật sự đẹp",
    "không hề đẹp", "không quá đẹp",
    "không ngon", "không ngon lắm", "không được ngon", "không được ngon lắm",
    "chưa ngon", "chưa được ngon", "không thực sự ngon", "không thật sự ngon",
    "không hề ngon", "không quá ngon",
    "không sạch", "không sạch lắm", "không sạch sẽ", "chưa sạch",
    "chưa sạch sẽ", "không được sạch", "không được sạch sẽ",
    "không thực sự sạch", "không hề sạch",
    "không hài lòng", "chưa hài lòng", "không được hài lòng",
    "không thực sự hài lòng", "không thật sự hài lòng", "không hề hài lòng",
    "không thoải mái", "chưa thoải mái", "không được thoải mái",
    "không thực sự thoải mái", "không hề thoải mái",
    "không thân thiện", "chưa thân thiện", "không được thân thiện",
    "không thực sự thân thiện", "không hề thân thiện",
    "không chuyên nghiệp", "chưa chuyên nghiệp", "không được chuyên nghiệp",
    "không thực sự chuyên nghiệp", "thiếu chuyên nghiệp",
    "không thú vị", "không thú vị lắm", "chưa thú vị",
    "không thực sự thú vị", "không hề thú vị",
    "không ấn tượng", "không ấn tượng lắm", "chưa ấn tượng",
    "không thực sự ấn tượng", "không hề ấn tượng",
    "không tuyệt vời", "không được tuyệt vời", "chưa tuyệt vời",
    "không thực sự tuyệt vời", "không hề tuyệt vời",
    "không phù hợp", "chưa phù hợp", "không thực sự phù hợp",
    "không tiện lợi", "không thuận tiện", "không hữu ích",
    "không đáng tiền", "chưa đáng tiền", "không xứng đáng",
    "không chất lượng", "chất lượng không tốt", "chất lượng kém",
    "không an toàn", "chưa an toàn", "không yên tâm", "không an tâm",
    "không vui", "chưa vui", "không thích", "chẳng thích", "không yêu thích",
    "không nhiệt tình", "thiếu nhiệt tình", "không chu đáo", "thiếu chu đáo",
    "không đúng giờ", "không hợp lý", "không đáng trải nghiệm",
    "không như mong đợi", "không như kỳ vọng", "không đạt kỳ vọng",
    "không đúng như mô tả", "không như mô tả", "không như quảng cáo",

    "tệ", "rất tệ", "quá tệ", "cực kỳ tệ", "tệ hại", "tệ nhất",
    "tồi", "rất tồi", "quá tồi", "tồi tệ", "tồi tệ nhất",
    "kém", "rất kém", "quá kém", "dở", "rất dở", "quá dở",
    "thất vọng", "rất thất vọng", "vô cùng thất vọng", "quá thất vọng",
    "khó chịu", "rất khó chịu", "bực mình", "bực bội", "tức giận", "ức chế",
    "buồn", "hụt hẫng", "chán", "quá chán", "chán nản", "mệt mỏi",
    "lo lắng", "sợ hãi", "hoảng sợ", "ám ảnh", "kinh khủng", "khủng khiếp",
    "thảm họa", "tai họa", "lừa đảo", "bị lừa", "gian dối", "phí tiền",
    "vô trách nhiệm", "bất lịch sự", "thô lỗ", "cáu gắt", "lạnh nhạt",
    "thiếu tôn trọng", "không tôn trọng", "thiếu trách nhiệm",
    "thái độ tệ", "thái độ kém", "thái độ không tốt",
    "phục vụ kém", "dịch vụ kém", "quản lý kém", "tổ chức kém",
    "trải nghiệm tệ", "trải nghiệm tồi tệ", "trải nghiệm đáng quên",
    "trải nghiệm đau thương", "chuyến đi tồi tệ", "chuyến đi đáng quên",
    "không chấp nhận được", "không thể chấp nhận", "không thể chấp nhận được",
    "không bao giờ quay lại", "sẽ không quay lại", "không muốn quay lại",
    "không giới thiệu", "không khuyến khích", "không nên đặt",
    "không nên đi", "không nên trải nghiệm",

    "chậm", "quá chậm", "trễ", "bị trễ", "trễ giờ", "muộn", "quá muộn",
    "chờ lâu", "chờ quá lâu", "mất thời gian", "lãng phí thời gian",
    "gấp gáp", "quá gấp gáp", "vội vàng", "quá ít thời gian",
    "thiếu thời gian", "không đủ thời gian", "không có đủ thời gian",
    "không có nhiều thời gian", "lịch trình dày", "lịch trình bất hợp lý",
    "sắp xếp kém", "sắp xếp lộn xộn", "tổ chức lộn xộn",
    "bị hủy", "hủy chuyến", "đổi lịch", "thay đổi lịch trình",
    "xe cũ", "xe bẩn", "xe chật", "ghế chật", "phòng chật",
    "phòng bẩn", "phòng cũ", "phòng có mùi", "khách sạn tệ",
    "khách sạn kém", "chỗ ở tệ", "chỗ ở kém", "không ngủ được",
    "ồn", "ồn ào", "quá ồn", "bẩn", "rất bẩn", "hôi", "ẩm mốc",
    "có mùi", "mùi khó chịu", "đông đúc", "quá đông", "chen lấn",
    "bất tiện", "rất bất tiện", "nguy hiểm", "mất an toàn",

    "đồ ăn tệ", "đồ ăn dở", "đồ ăn nguội", "đồ ăn ít",
    "thức ăn tệ", "thức ăn dở", "món ăn tệ", "món ăn dở",
    "khẩu phần ít", "không đủ ăn", "thiếu đồ ăn", "đồ uống tệ",
    "đắt", "quá đắt", "rất đắt", "giá cao", "giá quá cao",
    "giá không hợp lý", "chi phí cao", "phụ phí cao", "phụ thu cao",
    "lãng phí tiền", "không có giá trị", "giá trị kém",

    "không hoạt động", "không chạy", "không sử dụng được", "không dùng được",
    "không thể sử dụng", "bị hỏng", "bị lỗi", "bị hư", "hư hỏng",
    "không có sẵn", "bị mất", "thiếu nhân viên",
    "thiếu thông tin", "không quan tâm", "không hỗ trợ", "không hướng dẫn",
    "không giải thích", "không thông báo", "không liên hệ", "không phản hồi",
    "không nhận được", "không được cung cấp", "không được bao gồm",
    "không được thông báo", "không có thông tin", "không có hướng dẫn",
    "không có lời giải thích", "không thể liên lạc", "không thể giao tiếp",
    "không thể tận hưởng", "không chính xác", "không đáng tin",
    "không phục vụ", "không đón", "không đến", "không chia sẻ", "không thảo luận",
    "không làm gì", "để chúng tôi một mình", "không đếm", "không có cơ hội",
    "không đi cùng", "không nhắc nhở", "không nhắc", "không cho",
    "không đủ", "không đạt yêu cầu", "không may", "không đáng",
    "phá hỏng", "làm hỏng chuyến đi",
]

NEUTRAL_PHRASES = [
    "bình thường", "khá bình thường", "rất bình thường",
    "trung bình", "ở mức trung bình", "mức trung bình",
    "tạm được", "tạm ổn", "tàm tạm", "cũng được", "cũng ổn",
    "khá ổn", "ổn thôi", "ở mức ổn", "nói chung ổn",
    "chấp nhận được", "có thể chấp nhận", "không có gì đặc biệt",
    "không quá nổi bật", "không nổi bật", "không rõ", "khó đánh giá",
    "không có ý kiến", "không cảm xúc", "bình ổn",
    "không tệ", "không quá tệ", "không tồi", "không quá tồi",
    "không đến nỗi tệ", "không đến mức tệ", "không sao",
    "không có vấn đề", "không vấn đề gì", "không có vấn đề gì",
    "không phàn nàn", "không có gì phàn nàn",
]

POSITIVE_PHRASES = [

    "tốt", "khá tốt", "tốt bụng", "đẹp", "khá đẹp", "ngon", "khá ngon",
    "ổn", "ổn áp", "hài lòng", "khá hài lòng", "ưng ý", "thỏa mãn", "thoả mãn",
    "thích", "yêu thích", "vui", "vui vẻ", "dễ chịu", "thoải mái",
    "thú vị", "khá thú vị", "ấn tượng", "đáng nhớ", "đáng trải nghiệm",
    "đáng tham quan", "đáng thử", "đáng đi", "đáng tiền", "xứng đáng",
    "chất lượng", "chất lượng tốt", "hiệu quả", "hữu ích", "phù hợp",
    "hợp lý", "thuận tiện", "tiện lợi", "an toàn", "an tâm", "yên tâm",

    "nhiệt tình", "thân thiện", "chuyên nghiệp", "chu đáo", "tận tâm",
    "tử tế", "lịch sự", "dễ thương", "vui tính", "hòa đồng", "niềm nở",
    "nồng nhiệt", "kiên nhẫn", "cẩn thận", "trách nhiệm", "đáng tin",
    "hỗ trợ tốt", "hỗ trợ nhiệt tình", "phục vụ tốt", "dịch vụ tốt",
    "chăm sóc tốt", "tư vấn tốt", "hướng dẫn tốt", "giải thích rõ ràng",
    "giao tiếp tốt", "xử lý nhanh", "phản hồi nhanh", "quan tâm khách hàng",

    "đúng giờ", "nhanh chóng", "sắp xếp tốt", "tổ chức tốt",
    "lịch trình hợp lý", "lịch trình phù hợp", "di chuyển thuận tiện",
    "xe sạch", "xe thoải mái", "ghế thoải mái", "phòng đẹp",
    "phòng sạch", "phòng sạch sẽ", "phòng rộng", "khách sạn tốt",
    "chỗ ở tốt", "ngủ ngon", "yên tĩnh", "thoáng mát", "tiện nghi",

    "sạch", "sạch sẽ", "đồ ăn ngon", "thức ăn ngon", "món ăn ngon",
    "hợp khẩu vị", "đa dạng", "tươi ngon", "giá hợp lý", "giá tốt",
    "giá rẻ", "rẻ", "tiết kiệm", "phong cảnh đẹp", "cảnh đẹp",
    "khung cảnh đẹp", "thiên nhiên đẹp", "không gian đẹp",
    "không gian thoáng", "hoạt động thú vị", "trải nghiệm tốt",
    "chuyến đi vui", "chuyến đi đáng nhớ", "nên trải nghiệm",
    "nên tham quan", "nên thử", "có thể giới thiệu",
]

VERY_POSITIVE_PHRASES = [

    "tuyệt vời", "rất tuyệt vời", "quá tuyệt vời", "cực kỳ tuyệt vời",
    "vô cùng tuyệt vời", "trên cả tuyệt vời", "không thể tuyệt hơn",
    "xuất sắc", "rất xuất sắc", "cực kỳ xuất sắc",
    "hoàn hảo", "rất hoàn hảo", "gần như hoàn hảo",
    "đỉnh", "quá đỉnh", "đỉnh cao", "đỉnh của chóp",
    "siêu tốt", "rất tốt", "quá tốt", "cực kỳ tốt", "cực kì tốt",
    "vô cùng tốt", "tốt ngoài mong đợi", "tốt hơn mong đợi",
    "trên cả mong đợi", "vượt mong đợi", "vượt xa mong đợi",

    "rất đẹp", "quá đẹp", "cực kỳ đẹp", "cực kì đẹp",
    "siêu đẹp", "vô cùng đẹp", "đẹp tuyệt", "đẹp tuyệt vời",
    "đẹp mê hồn", "đẹp ngoạn mục", "đẹp xuất sắc",
    "rất ngon", "quá ngon", "cực kỳ ngon", "cực kì ngon",
    "siêu ngon", "vô cùng ngon", "ngon tuyệt", "ngon xuất sắc",
    "rất thú vị", "quá thú vị", "cực kỳ thú vị", "siêu thú vị",
    "vô cùng thú vị", "trải nghiệm tuyệt vời", "trải nghiệm xuất sắc",
    "chuyến đi tuyệt vời", "chuyến đi hoàn hảo", "kỷ niệm tuyệt vời",

    "rất hài lòng", "quá hài lòng", "cực kỳ hài lòng", "cực kì hài lòng",
    "vô cùng hài lòng", "hoàn toàn hài lòng", "hài lòng tuyệt đối",
    "rất ưng ý", "quá ưng ý", "cực kỳ ưng ý", "hoàn toàn ưng ý",
    "rất thích", "quá thích", "cực kỳ thích", "cực kì thích",
    "siêu thích", "vô cùng yêu thích", "cực kỳ yêu thích",
    "rất vui", "quá vui", "cực kỳ vui", "vô cùng vui",
    "rất phấn khích", "cực kỳ phấn khích",
    "rất ấn tượng", "quá ấn tượng", "cực kỳ ấn tượng",
    "cực kì ấn tượng", "vô cùng ấn tượng", "ấn tượng mạnh",

    "rất nhiệt tình", "cực kỳ nhiệt tình", "vô cùng nhiệt tình",
    "rất thân thiện", "cực kỳ thân thiện", "vô cùng thân thiện",
    "rất chuyên nghiệp", "cực kỳ chuyên nghiệp",
    "rất chu đáo", "cực kỳ chu đáo", "vô cùng tận tâm",
    "dịch vụ tuyệt vời", "dịch vụ xuất sắc", "phục vụ tuyệt vời",
    "hướng dẫn viên tuyệt vời", "hướng dẫn viên xuất sắc",
    "rất đáng tiền", "cực kỳ đáng tiền", "hoàn toàn xứng đáng",
    "rất đáng trải nghiệm", "cực kỳ đáng trải nghiệm",

    "nhất định quay lại", "chắc chắn quay lại", "sẽ quay lại",
    "muốn quay lại lần nữa", "nhất định sẽ quay lại",
    "nhất định giới thiệu", "chắc chắn giới thiệu", "sẽ giới thiệu",
    "rất đáng giới thiệu", "hoàn toàn khuyến khích",
    "khuyên mọi người nên thử", "khuyên mọi người nên trải nghiệm",
]

POLARITY_BASE_PHRASES = [
    "tốt", "đẹp", "ngon", "sạch", "sạch sẽ", "hài lòng", "thoải mái",
    "thân thiện", "chuyên nghiệp", "nhiệt tình", "chu đáo", "tận tâm",
    "lịch sự", "dễ thương", "vui", "thú vị", "ấn tượng", "an toàn",
    "tiện lợi", "thuận tiện", "hợp lý", "đáng tiền", "đáng trải nghiệm",
    "chất lượng", "nhanh", "đúng giờ", "rộng", "yên tĩnh", "đa dạng",
    "tươi ngon", "rẻ",
]
NEGATION_PREFIXES = ["không", "chưa", "chẳng", "không hề", "không thực sự"]
INTENSIFIER_PREFIXES = ["rất", "quá", "cực kỳ", "cực kì", "vô cùng", "siêu"]

NEGATIVE_PHRASES = sorted(
    set(NEGATIVE_PHRASES)
    | {
        f"{prefix} {phrase}"
        for prefix in NEGATION_PREFIXES
        for phrase in POLARITY_BASE_PHRASES
    }
)
VERY_POSITIVE_PHRASES = sorted(
    set(VERY_POSITIVE_PHRASES)
    | {
        f"{prefix} {phrase}"
        for prefix in INTENSIFIER_PREFIXES
        for phrase in POLARITY_BASE_PHRASES
    }
)

# === TỪ VỰNG BỔ SUNG TỪ BỘ DỮ LIỆU BÌNH LUẬN ===
# Chỉ bổ sung, không xóa hoặc thay thế từ/cụm từ gốc.
ADDED_ASPECT_KEYWORDS = {
    "nhan_su_dich_vu": [
        "người điều phối", "đại lý lữ hành", "công ty lữ hành",
        "nhà điều hành tour", "nhà điều hành", "đại diện tour",
        "người tổ chức", "đội ngũ nhân viên", "đơn vị tổ chức",
        "điều hành viên", "tài xế xe buýt", "nhân viên lễ tân",
        "nhân viên khách sạn", "chủ khách sạn", "người phục vụ",
        "người lái xe", "hướng dẫn địa phương",
        "hướng dẫn viên địa phương", "công ty du lịch",
        "chăm sóc khách hàng", "bộ phận chăm sóc khách hàng",
    ],
    "lich_trinh_di_chuyen_luu_tru": [
        "điểm trả", "giờ trả", "thời lượng tour", "thời gian đón",
        "thời gian trả", "trung chuyển", "chuyển tuyến", "chuyển xe",
        "kẹt xe", "nghỉ đêm", "hostel", "villa", "lodge",
        "nhận phòng", "trả phòng", "check out", "địa điểm trả",
        "đón và trả", "đổi xe", "xe trung chuyển", "xe limousine",
        "xe jeep", "xe giường nằm", "xe buýt giường nằm", "tàu đêm",
        "tàu hỏa", "tàu du lịch", "tàu cao tốc", "du thuyền",
        "thuyền máy", "cầu tàu", "bến tàu", "bến xe", "ga tàu",
        "nhà ga", "trạm dừng", "trạm nghỉ", "giờ xuất phát",
        "giờ khởi hành", "hành trình tour", "chuyến xe", "pickup",
        "lều", "ổ cắm", "wi fi",
    ],
    "an_uong_gia_ca": [
        "phí bổ sung", "khoản phí", "tính phí", "bị tính phí", "thu phí",
        "tiền hoàn lại", "hoàn lại tiền", "giá trị", "phở",
        "đồ ăn nhẹ", "ăn chay", "snack", "sandwich", "ăn sáng",
        "ăn trưa", "ăn tối", "đồ ăn chay", "ẩm thực địa phương",
        "món ăn địa phương", "tiệc buffet", "bữa buffet", "phí ẩn",
        "phí vào cửa", "phí tham quan", "phí phát sinh", "phí dịch vụ",
        "phí thêm", "trả thêm tiền", "phải trả thêm tiền",
        "thanh toán bằng thẻ", "tiền mặt", "hoàn trả tiền",
        "giá trị đồng tiền", "đáng giá", "rau củ", "thịt heo", "bún",
    ],
    "trai_nghiem_diem_den": [
        "điểm ngắm cảnh", "trời lạnh", "ngắm cảnh", "lặn biển",
        "leo núi", "gió mạnh", "chèo kayak", "bể bơi", "bản làng",
        "điểm tham quan", "bãi biển", "hang động", "hòn đảo",
        "đảo nhỏ", "thác nước", "thác bạc", "cảnh quan", "quang cảnh",
        "khung cảnh", "toàn cảnh", "đỉnh núi", "leo dốc",
        "leo cầu thang", "chụp ảnh đẹp", "thời tiết xấu", "rác thải",
        "mùi hôi", "mũ bảo hiểm", "dây an toàn", "zipline",
        "snorkeling",
    ],
}

ADDED_NEGATIVE_PHRASES = [
    "phút cuối cùng", "đáng thất vọng", "mệt lả", "mệt nhoài",
    "không xứng với giá tiền", "bị ép mua", "bị bỏ quên",
    "phân biệt đối xử", "đắt cắt cổ", "khinh thường", "gây nhầm lẫn",
    "không linh hoạt", "hỏng hoàn toàn", "rất khó khăn", "không rõ ràng",
    "không đáng giá", "quá đông đúc", "nhàm chán", "đến muộn",
    "đến trễ", "đón muộn", "bắt đầu muộn", "rất muộn",
    "xe buýt đến muộn", "bị chậm trễ", "đã bị hủy", "bị hủy bỏ",
    "hủy chuyến đi", "hủy chuyến tham quan", "hủy do thời tiết",
    "không có chỗ ngồi", "không có hướng dẫn viên",
    "không thông báo trước", "vệ sinh kém", "giao tiếp kém",
    "bị phá hỏng", "lãng phí tiền bạc", "tốn kém", "khá đắt",
    "thật tệ", "thật thất vọng", "thật đáng thất vọng",
    "thực sự thất vọng", "rất đáng thất vọng", "đáng thất vọng nhất",
    "điều đáng thất vọng", "thất vọng với", "thất vọng về",
    "thất vọng vì", "thất vọng nhất", "tour tồi tệ",
    "tour tồi tệ nhất", "trải nghiệm tồi", "trải nghiệm tồi tệ nhất",
    "trải nghiệm tệ nhất", "bữa trưa rất tệ",
]

ADDED_NEUTRAL_PHRASES = [
    "bình thường thôi", "vừa phải", "vừa đủ", "tạm chấp nhận",
    "ở mức chấp nhận được", "không có gì nổi bật", "không quá đặc biệt",
    "không tốt cũng không tệ", "không hay cũng không dở", "khá cơ bản",
    "ở mức vừa phải", "không xuất sắc", "không quá nổi trội",
    "ở mức chấp nhận", "cũng tạm ổn", "cũng tạm được",
    "không quá ấn tượng", "không tệ nhưng", "không quá tệ nhưng",
]

ADDED_POSITIVE_PHRASES = [
    "xứng với số tiền", "giàu kiến thức", "chuẩn giờ", "đáp ứng kỳ vọng",
    "đẹp mắt", "được sắp xếp tốt", "giá trị tốt", "đáng với số tiền",
    "được tổ chức tốt", "đồ ăn đều ngon", "đẹp như tranh vẽ",
    "điều tôi thích nhất", "yêu thích nhất", "thông tin hữu ích",
    "quản lý tốt", "quang cảnh đẹp", "cảnh quan đẹp", "phối hợp tốt",
    "nước chấm ngon", "nói tiếng anh tốt", "lên kế hoạch tốt",
    "giải thích chi tiết", "chăm sóc chu đáo", "một lựa chọn tốt",
    "lựa chọn tốt",
]

ADDED_VERY_POSITIVE_PHRASES = [
    "thật sự tuyệt vời", "thực sự tuyệt vời", "thật tuyệt vời",
    "tuyệt vời ngoài mong đợi", "tuyệt hảo", "hoàn mỹ",
    "một trải nghiệm tuyệt vời", "khoảng thời gian tuyệt vời",
    "thời gian tuyệt vời", "vô cùng đáng nhớ", "tour tuyệt vời",
    "tour rất tốt", "đồ ăn tuyệt vời", "đồ ăn rất ngon",
    "thức ăn rất ngon", "buffet rất ngon", "bữa trưa rất ngon",
    "địa điểm rất đẹp", "đảo rất đẹp", "cảnh rất đẹp",
    "cảnh tuyệt vời", "cảnh đẹp tuyệt vời", "phong cảnh rất đẹp",
    "phong cảnh tuyệt vời", "khung cảnh tuyệt vời", "hòn đảo rất đẹp",
    "tham quan rất đẹp", "chụp ảnh rất đẹp", "chụp ảnh tuyệt vời",
    "được tổ chức rất tốt", "tổ chức rất tốt", "sắp xếp rất tốt",
    "hành trình rất tốt", "hành trình tuyệt vời", "dịch vụ rất tốt",
    "phục vụ rất tốt", "hướng dẫn rất tốt", "giao tiếp rất tốt",
    "tiếng anh rất tốt", "thực sự rất đẹp", "thực sự rất tốt",
    "rất tốt bụng", "rất đẹp và đáng giá", "rất đẹp và sạch sẽ",
    "chuyến đi rất tốt", "mọi thứ đều hoàn hảo",
]

for _aspect, _keywords in ADDED_ASPECT_KEYWORDS.items():
    ASPECT_KEYWORDS[_aspect].extend(
        keyword for keyword in _keywords if keyword not in ASPECT_KEYWORDS[_aspect]
    )

for _target, _new_phrases in (
    (NEGATIVE_PHRASES, ADDED_NEGATIVE_PHRASES),
    (NEUTRAL_PHRASES, ADDED_NEUTRAL_PHRASES),
    (POSITIVE_PHRASES, ADDED_POSITIVE_PHRASES),
    (VERY_POSITIVE_PHRASES, ADDED_VERY_POSITIVE_PHRASES),
):
    _target.extend(phrase for phrase in _new_phrases if phrase not in _target)



# === TỪ VỰNG BỔ SUNG CÓ CHỌN LỌC ===
# Chỉ bổ sung từ/cụm từ; không thay đổi logic xử lý phía sau.
EXTRA_ASPECT_KEYWORDS = {
    "nhan_su_dich_vu": [
        "người phụ trách", "đội ngũ", "hài hước", "am hiểu", "hiểu biết",
        "nói tiếng anh", "nhiều thông tin", "kiên nhẫn", "tận tình",
    ],
    "lich_trinh_di_chuyen_luu_tru": [
        "điểm dừng", "phương tiện", "phương tiện di chuyển",
        "xe đưa đón", "điểm đón", "xếp hàng",
    ],
    "an_uong_gia_ca": [
        "thực phẩm", "cơm", "trái cây", "chai nước", "hương vị", "ngon miệng",
        "món ăn việt nam", "rau", "bia", "tráng miệng", "đồng tiền bát gạo",
        "số tiền bỏ ra", "thực đơn", "khẩu vị",
    ],
    "trai_nghiem_diem_den": [
        "lặn với ống thở", "san hô", "bơi lội", "tắm biển", "chèo thuyền",
        "đạp xe", "thuyền thúng", "biểu diễn", "chương trình biểu diễn",
        "bảo tàng", "chùa", "đền", "phố cổ", "công viên",
        "đi bộ đường dài", "ngắm hoàng hôn", "ngắm bình minh",
    ],
}

EXTRA_NEGATIVE_PHRASES = [
    "lãng phí", "xếp hàng dài", "phải xếp hàng", "đã đóng cửa",
    "không có thông báo", "không ổn", "phí tiền bạc", "tốn thời gian",
    "khó hiểu", "không có xe", "không thể lên xe",
    "mất rất nhiều thời gian", "xe buýt không đến", "yêu cầu tiền boa",
    "không được hoàn lại",
]

EXTRA_NEUTRAL_PHRASES = [
    "thì ổn", "ổn nhưng", "chỉ ở mức", "trong tầm giá",
    "đi đều ổn", "cũng bình thường",
]

EXTRA_POSITIVE_PHRASES = [
    "suôn sẻ", "trọn vẹn", "phải chăng", "dễ dàng", "thư giãn", "ngon miệng",
    "nhiều thông tin", "am hiểu", "hiểu biết", "hài hước", "đáng giá",
    "tận tình", "kiên nhẫn", "rất tiện", "khó quên",
]

EXTRA_VERY_POSITIVE_PHRASES = [
    "tuyệt đẹp", "đáng kinh ngạc", "ngoạn mục", "không thể bỏ qua",
    "đáng để ghé thăm", "rất khuyến khích", "một ngày tuyệt vời",
    "rất am hiểu", "rất hài hước", "rất đáng giá",
    "chắc chắn sẽ giới thiệu", "nhất định phải thử", "rất tận tình",
    "rất kiên nhẫn",
]

for _aspect, _keywords in EXTRA_ASPECT_KEYWORDS.items():
    ASPECT_KEYWORDS[_aspect].extend(
        keyword for keyword in _keywords if keyword not in ASPECT_KEYWORDS[_aspect]
    )

for _target, _new_phrases in (
    (NEGATIVE_PHRASES, EXTRA_NEGATIVE_PHRASES),
    (NEUTRAL_PHRASES, EXTRA_NEUTRAL_PHRASES),
    (POSITIVE_PHRASES, EXTRA_POSITIVE_PHRASES),
    (VERY_POSITIVE_PHRASES, EXTRA_VERY_POSITIVE_PHRASES),
):
    _target.extend(phrase for phrase in _new_phrases if phrase not in _target)

def clean_text(text, keep_separators=False):
    if pd.isna(text):
        return ""
    text = str(text)
    for e, v in EMOJI_MAP.items():
        text = text.replace(e, f" {v} ")
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"https?://\S+|www\.\S+|<[^>]+>", " ", text)
    text = re.sub(r"\b[1-5]\s*/\s*5\b|\b[1-5]\s*(sao|star)\b", " ", text, flags=re.I)
    for src, dst in sorted(ABBR_MAP.items(), key=lambda x: len(x[0]), reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(src)}(?!\w)", dst, text, flags=re.IGNORECASE)
    pattern = (
        r"[^0-9a-zA-ZÀ-ỹĐđ\s,.!?;:]+"
        if keep_separators
        else r"[^0-9a-zA-ZÀ-ỹĐđ\s]+"
    )
    text = re.sub(pattern, " ", text)
    return re.sub(r"\s+", " ", text).strip()

def preprocess_text(text):
    return clean_text(text)

def has_keyword(text, kw):
    return f" {kw} " in f" {text} "

def compile_phrase_pattern(phrases):
    phrases = sorted(
        set(phrases),
        key=lambda phrase: (len(phrase.split()), len(phrase)),
        reverse=True,
    )
    return re.compile(
        r"(?<!\w)(?:" + "|".join(map(re.escape, phrases)) + r")(?!\w)"
    )

def consume_phrases(text, pattern):
    remaining, score = pattern.subn(" ", text)
    return score, re.sub(r"\s+", " ", remaining).strip()

NEUTRAL_PATTERN = compile_phrase_pattern(NEUTRAL_PHRASES)
NEGATIVE_PATTERN = compile_phrase_pattern(NEGATIVE_PHRASES)
VERY_POSITIVE_PATTERN = compile_phrase_pattern(VERY_POSITIVE_PHRASES)
POSITIVE_PATTERN = compile_phrase_pattern(POSITIVE_PHRASES)

def _detect_sentiment_clean(text):
    if not text:
        return "trung_lap"

    neutral_score, remaining = consume_phrases(text, NEUTRAL_PATTERN)
    neg_score, remaining = consume_phrases(remaining, NEGATIVE_PATTERN)
    very_pos_score, remaining = consume_phrases(remaining, VERY_POSITIVE_PATTERN)
    pos_score, _ = consume_phrases(remaining, POSITIVE_PATTERN)

    if neg_score > 0 and neg_score >= pos_score + very_pos_score:
        return "tieu_cuc"
    if very_pos_score > 0 and very_pos_score * 2 + pos_score > neg_score:
        return "rat_tich_cuc"
    if pos_score > neg_score:
        return "tich_cuc"
    if neg_score > 0:
        return "tieu_cuc"
    if neutral_score > 0:
        return "trung_lap"
    return "trung_lap"

def _detect_aspects_clean(text):
    found = [
        asp for asp in ASPECT_LABELS
        if any(has_keyword(text, kw) for kw in ASPECT_KEYWORDS[asp])
    ]
    if not found and _detect_sentiment_clean(text) != "trung_lap":
        found.append("trai_nghiem_diem_den")
    return found

def split_clauses(clean_text_with_separators):
    parts = re.split(
        r"[.!?;:,\n]+|\s+(?:nhưng|tuy nhiên|dù vậy|mặc dù|trong khi|còn|song)\s+",
        clean_text_with_separators,
    )
    return [part.strip() for part in parts if part.strip()]

def get_aspect_context(clauses, aspect):
    matched = [
        clause
        for clause in clauses
        if any(has_keyword(clause, keyword) for keyword in ASPECT_KEYWORDS[aspect])
    ]
    return " ".join(matched)

def make_sentiment_input(text, aspect):
    cleaned_with_separators = clean_text(text, keep_separators=True)
    clauses = split_clauses(cleaned_with_separators)
    context = get_aspect_context(clauses, aspect) or clean_text(text)
    return f"{context} [KHIA_CANH] {aspect}"

def make_output_row(row):
    raw_text = str(row[TEXT_COL]).strip()
    clean_with_separators = clean_text(raw_text, keep_separators=True)
    clean = re.sub(r"[^0-9a-zA-ZÀ-ỹĐđ\s]+", " ", clean_with_separators)
    clean = re.sub(r"\s+", " ", clean).strip()

    aspects = _detect_aspects_clean(clean)
    clauses = split_clauses(clean_with_separators)
    out = {
        TOUR_COL: str(row[TOUR_COL]).strip(),
        RAW_COL: raw_text,
        CLEAN_COL: clean,
    }
    for asp in ASPECT_LABELS:
        if asp in aspects:
            context = get_aspect_context(clauses, asp) or clean
            out[asp] = 1
            out[CX_COLS[asp]] = _detect_sentiment_clean(context)
        else:
            out[asp] = 0
            out[CX_COLS[asp]] = "none"
    return out

def main():
    if not os.path.exists(SRC_FILE):
        raise FileNotFoundError(f"Không tìm thấy file đầu vào: {SRC_FILE}")
    df = pd.read_csv(SRC_FILE, encoding="utf-8-sig")
    missing = [c for c in [TOUR_COL, TEXT_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"File đầu vào thiếu cột: {missing}")

    input_rows = len(df)
    df = df[[TOUR_COL, TEXT_COL]].copy()
    df[TOUR_COL] = df[TOUR_COL].fillna("").astype(str).str.strip()
    df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str).str.strip()

    empty_mask = df[TEXT_COL].eq("")
    empty_removed = int(empty_mask.sum())
    df = df.loc[~empty_mask].copy()

    before_deduplication = len(df)
    norm_key = df[TEXT_COL].map(
        lambda value: re.sub(
            r"[^0-9a-zà-ỹđ\s]+",
            " ",
            unicodedata.normalize("NFC", str(value)).lower(),
        )
    ).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.loc[
        ~pd.Series(
            list(zip(df[TOUR_COL], norm_key)), index=df.index
        ).duplicated(keep="first")
    ].reset_index(drop=True)
    duplicate_removed = before_deduplication - len(df)

    if df.empty:
        raise ValueError("Không còn bình luận hợp lệ sau khi làm sạch.")

    rows = [make_output_row(row) for _, row in df.iterrows()]
    out = pd.DataFrame(rows, columns=OUT_COLS)

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    out.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")
    report = {
        "source_file": SRC_FILE,
        "output_file": OUT_FILE,
        "input_rows": input_rows,
        "empty_reviews_removed": empty_removed,
        "duplicate_reviews_removed": duplicate_removed,
        "output_rows": len(out),
        "text_representation": PREPROCESSING_VERSION,
        "word_segmentation": None,
        "deduplication_columns": [TOUR_COL, TEXT_COL],
    }
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    print(
        f"Xuất {len(out):,} dòng vào {OUT_FILE}; "
        f"loại {empty_removed:,} dòng rỗng và "
        f"{duplicate_removed:,} dòng trùng."
    )

if __name__ == "__main__":
    main()
