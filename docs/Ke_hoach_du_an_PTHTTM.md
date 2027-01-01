# Học phần Phát triển các Hệ thống Thông minh — Kế hoạch Dự án


## Phần 1: Phiếu Kế hoạch Dự án

| Hạng mục | Nội dung chi tiết |
| :--- | :--- |
| **Môn học** | Phát triển các hệ thống thông minh |
| **Tên nhóm** | `Nhóm 2` |
| **Trưởng nhóm / Các thành viên nhóm** | 1. `Phạm Phương Anh — Trưởng nhóm`<br>2. `Lê Phương Linh`<br>3. `Bùi Đức Lợi` |
| **Tên đề tài** | **Hệ thống Trợ lý Tự động Trả lời Câu hỏi Dựa trên Tài liệu Nội bộ (RAG-based Document QA Assistant)** |
| **Mục tiêu** | - Xây dựng một trợ lý ảo (Chatbot) giúp sinh viên PTIT hỏi đáp nhanh và chính xác các thông tin về quy chế, thủ tục, hướng dẫn học tập bằng tiếng Việt. Mọi câu trả lời đều phải **đính kèm tên tài liệu và số trang trích dẫn** để đảm bảo tin cậy, hạn chế tình trạng AI tự bịa thông tin.<br>- **Đáp ứng chuẩn đầu ra CLO1:** Thử nghiệm và so sánh có cơ sở ít nhất 4 phương pháp tìm kiếm tài liệu (`BM25`, `Vietnamese-Bi-Encoder`, `BGE-M3`, `Google Embedding`) kết hợp với 3 mô hình ngôn ngữ miễn phí (`Gemini 2.5 Flash`, `Llama 3`, `Mistral`) thông qua bộ tiêu chí đánh giá `Ragas` và tốc độ phản hồi.<br>- **Đáp ứng chuẩn đầu ra CLO2:** Xây dựng và vận hành hệ thống hoàn chỉnh theo quy trình LLMOps: lưu trữ vector bằng `ChromaDB`, xử lý API bằng `FastAPI`, giao diện web bằng `React (Vite)`, theo dõi thử nghiệm và quản lý prompt bằng `MLflow`, đóng gói toàn bộ bằng `Docker Compose` và tự động kiểm tra mã nguồn qua `GitHub Actions`. |
| **Tóm tắt dự án** | Hiện nay, sinh viên PTIT thường mất nhiều thời gian khi phải tự tìm thông tin nằm rải rác trong hàng chục văn bản quy chế, sổ tay và mẫu đơn dài hàng trăm trang. Để giải quyết vấn đề này, nhóm xây dựng hệ thống trợ lý hỏi đáp dựa trên kỹ thuật **RAG (Tìm kiếm thông tin kết hợp sinh câu trả lời)**. Quy trình thực hiện gồm: làm sạch và chuẩn hóa kho tài liệu của trường, chuyển đổi thành dữ liệu vector đưa vào `ChromaDB`, tiến hành thử nghiệm để chọn ra bộ tìm kiếm và mô hình trả lời tốt nhất trên tập câu hỏi mẫu, sau đó hoàn thiện thành ứng dụng Web Chatbot chạy đồng bộ trong `Docker Compose`. |
| **Phương pháp** | - **Chuẩn bị và xử lý dữ liệu:** Kiểm tra toàn bộ file `.pdf` và `.docx` trong kho tài liệu, lọc bỏ các file ảnh scan không đọc được chữ, trích xuất nội dung văn bản và bảng biểu, chuẩn hóa tiếng Việt, xóa phần đầu/cuối trang bị lặp, gắn thông tin nguồn (tên file, số trang) rồi chia thành các đoạn nhỏ vừa đủ để tìm kiếm chính xác.<br>- **Thử nghiệm và chọn mô hình (CLO1):** Thực hiện đánh giá qua 2 bước bằng các API miễn phí:<br>  + *Bước 1 (Chọn bộ tìm kiếm):* So sánh 4 phương pháp tìm kiếm (`BM25`, `Vietnamese-Bi-Encoder`, `BGE-M3`, `Google Embedding`) dựa trên độ chính xác của đoạn văn tìm được và thời gian phản hồi.<br>  + *Bước 2 (Chọn mô hình trả lời):* Lấy 1–2 bộ tìm kiếm tốt nhất ghép lần lượt với 3 mô hình miễn phí (`Gemini 2.5 Flash`, `Llama 3`, `Mistral`), chấm điểm chất lượng câu trả lời bằng `Ragas` và lưu toàn bộ kết quả lên `MLflow`. *(Nhóm không huấn luyện lại mô hình gốc để tránh làm sai lệch thông tin và phù hợp với máy tính không có GPU).*<br>- **Xây dựng và vận hành hệ thống (CLO2):** Tách biệt rõ phần giao diện (`React`), phần xử lý logic (`FastAPI`), cơ sở dữ liệu (`ChromaDB`) và hệ thống theo dõi (`MLflow`). Quản lý các phiên bản câu lệnh (Prompt), ghi lại lịch sử hỏi đáp để theo dõi độ trễ, đóng gói chạy chung qua `Docker Compose` và kiểm thử tự động mỗi khi cập nhật code trên `GitHub Actions`. |
| **Dữ liệu** | - **Kho tài liệu nội bộ (`Document_Files/`):** Gồm **28 văn bản** thực tế dành cho sinh viên PTIT (định dạng `.pdf` và `.docx`), bao gồm: *Sổ tay sinh viên PTIT 2025*, *Quy chế nghiên cứu khoa học*, *Quy định thực tập và đồ án tốt nghiệp*, *Hướng dẫn đăng ký học tập*, *Hướng dẫn thủ tục hành chính* và *12 mẫu đơn sinh viên*.<br>- **Tập câu hỏi kiểm thử (`golden_dataset.csv`):** Bộ 30–35 câu hỏi – đáp án chuẩn thực tế sinh viên hay thắc mắc kèm tài liệu đối chiếu do nhóm tự biên soạn, rà soát kỹ lưỡng và chia đều cho các nhóm tài liệu trên. |
| **Đầu ra mong muốn đạt được** | 1. **Hệ thống xử lý và đánh giá hoàn chỉnh:** Bộ mã nguồn làm sạch dữ liệu, nạp tài liệu vào `ChromaDB`, chạy đánh giá tự động và kiểm thử đơn vị.<br>2. **Ứng dụng Web Chatbot chạy thực tế:** Giao diện `React` cho phép sinh viên đặt câu hỏi tiếng Việt, xem trích dẫn nguồn (tên file, số trang) và có thể tải thêm tài liệu mới trực tiếp trên web.<br>3. **Báo cáo so sánh thực nghiệm (CLO1):** Bảng số liệu và biểu đồ trực quan trên `MLflow` chứng minh lý do chọn cấu hình mô hình tối ưu.<br>4. **Hồ sơ bàn giao:** Kế hoạch dự án, Báo cáo thiết kế kiến trúc hệ thống, Slide thuyết trình bảo vệ và Video demo dự phòng. |
| **Vai trò của từng thành viên trong nhóm** | - **Thành viên 1 (`Phạm Phương Anh` — Trưởng nhóm, Dữ liệu & Lõi tìm kiếm):** Điều phối chung; khảo sát, lọc và làm sạch kho tài liệu; viết quy trình cắt đoạn và đưa dữ liệu vào `ChromaDB`; chủ trì biên soạn bộ 30–35 câu hỏi – đáp án chuẩn (`golden_dataset.csv`), viết kiểm thử đơn vị và tổng hợp Báo cáo.<br>- **Thành viên 2 (`Lê Phương Linh` — Thử nghiệm & Đánh giá mô hình):** Phụ trách thực nghiệm so sánh 4 bộ tìm kiếm và 3 mô hình ngôn ngữ bằng `Ragas`; thiết lập `MLflow` để lưu kết quả, quản lý phiên bản Prompt, ghi nhận độ trễ và xuất biểu đồ báo cáo.<br>- **Thành viên 3 (`Bùi Đức Lợi` — Backend, Giao diện & Triển khai):** Thiết lập kho lưu trữ Git và môi trường chung; xây dựng API kết nối với `FastAPI`; thiết kế giao diện Chatbot trên `React (Vite)`; đóng gói hệ thống bằng `Docker Compose`, cài đặt kiểm tra tự động trên `GitHub Actions` và vẽ sơ đồ kiến trúc. |
| **Tóm tắt lịch trình** | Dự án được triển khai liên tục trong **13 ngày (25/12/2026 – 06/01/2027)**, chia làm **4 giai đoạn** gối đầu nhau:<br>- **Giai đoạn 1 (25/12 – 28/12/2026):** Khởi động dự án, lọc và làm sạch kho 28 tài liệu, nạp dữ liệu vào `ChromaDB`, hoàn thiện bộ 30–35 câu hỏi chuẩn (`golden_dataset.csv`) và chạy thử luồng RAG cơ bản.<br>- **Giai đoạn 2 (29/12/2026 – 01/01/2027):** Chạy thực nghiệm so sánh các mô hình trên `MLflow` để chốt cấu hình tối ưu; hoàn thành API `FastAPI`, kiểm thử đơn vị, quản lý phiên bản Prompt và ghi nhận lịch sử hỏi đáp.<br>- **Giai đoạn 3 (02/01 – 04/01/2027):** Hoàn thiện giao diện web `React (Vite)` (hỗ trợ trích dẫn và tải file mới); đóng gói toàn bộ hệ thống bằng `Docker Compose` (4 dịch vụ) và thiết lập kiểm tra tự động trên `GitHub Actions`.<br>- **Giai đoạn 4 (05/01 – 06/01/2027):** Kiểm thử toàn diện như người dùng thật, quay video demo dự phòng, xuất biểu đồ kết quả, sơ đồ kiến trúc và hoàn thiện báo cáo, slide bảo vệ. |
| **Nhận xét của giáo viên** |  |

---

## Phần 2: Chi tiết từng giai đoạn thực hiện (Kế hoạch 13 ngày: 25/12/2026 – 06/01/2027)

### Giai đoạn 1: Chuẩn bị nền tảng và xử lý dữ liệu (25/12 – 28/12/2026)
> **Mục tiêu giai đoạn:** Chốt phạm vi đề tài, thu thập đầy đủ 28 tài liệu từ các cổng thông tin của trường, thiết lập môi trường làm việc chung, lọc và làm sạch dữ liệu, nạp vào `ChromaDB`, hoàn thiện bộ câu hỏi mẫu và chạy thử luồng hỏi đáp cơ bản.

| Thời gian | Công việc cụ thể | Người phụ trách | Kết quả cần đạt |
| :--- | :--- | :--- | :--- |
| **25/12** | - **Bàn luận đề tài:** Chốt chủ đề là *Hệ thống trợ lý hỏi đáp thông tin học tập, quy chế và thủ tục dành cho sinh viên PTIT* đáp ứng CLO1 & CLO2.<br>- **Tìm kiếm, xác định và tổng hợp tài liệu:** Thu thập đủ **28 tài liệu** thuộc 6 nhóm từ trang Quản lý đào tạo và PTIT Slink (*Sổ tay sinh viên PTIT 2025*, *Quy chế NCKH*, *Quy định thực tập & đồ án tốt nghiệp*, *Hướng dẫn đăng ký học tập*, *Hướng dẫn thủ tục hành chính* và *12 mẫu đơn sinh viên*).<br>- **Thiết lập môi trường chung:** Tạo kho lưu trữ Git chung, thống nhất cấu trúc thư mục và môi trường cài đặt cho cả nhóm. | Cả nhóm (TV1 & TV3 chủ trì) | Chốt được phạm vi đề tài, tập hợp đủ 28 tài liệu nguồn ban đầu; cả 3 thành viên tải được kho Git và chạy đồng bộ môi trường làm việc. |
| **26/12** | **Kiểm tra và lọc toàn bộ 28 file trong `Document_Files/`:**<br>- Phân loại định dạng (file đọc được chữ vs file ảnh scan), đếm số trang và kiểm tra bảng biểu trong file Word.<br>- **Lọc tài liệu:** Kiểm tra nội dung trùng lặp/lồng nhau giữa các văn bản và loại bỏ tài liệu lạc chủ đề (không liên quan tới phạm vi hỗ trợ của nhóm).<br>- **Kiểm tra tính đồng nhất dữ liệu:** Rà soát các tài liệu phi cấu trúc để phát hiện file lẫn ảnh scan, văn bản lỗi font hoặc sai cấu trúc đọc. | TV1 + Cả nhóm | Có bảng kiểm kê danh sách tài liệu sạch (`inventory_report.csv`): phân định rõ file giữ lại và file loại bỏ (trùng lặp, lạc chủ đề, lỗi font/scan). |
| **27/12** | - Viết chương trình đọc và làm sạch văn bản từ file PDF/Word (giữ nguyên dấu tiếng Việt, đọc được nội dung trong bảng biểu, xóa tiêu đề lặp ở đầu/cuối trang và giữ lại tên file, số trang).<br>- Chia nhỏ văn bản thành từng đoạn hợp lý và nạp toàn bộ vào cơ sở dữ liệu vector `ChromaDB`.<br>- Đăng ký các API key miễn phí (`Google Gemini`, `Groq`, `HuggingFace`) và chạy thử kết nối với `MLflow` trên máy. | TV1 + TV2 | Văn bản trích xuất sạch, không lỗi font, giữ nguyên bảng biểu và nguồn gốc; dữ liệu nạp đầy đủ vào `ChromaDB` và gọi thử thành công các mô hình miễn phí + `MLflow`. |
| **28/12** | - **Tổng hợp bộ câu hỏi chuẩn (`golden_dataset.csv`):** Từ kho tài liệu đã lọc sạch, biên soạn và rà soát chéo **30–35 câu hỏi – đáp án chuẩn** sát thực tế sinh viên hay thắc mắc, kèm tên tài liệu và số trang đối chiếu.<br>- **Chạy thử luồng RAG cơ bản (Baseline):** Kết nối `ChromaDB` với một mô hình ngôn ngữ để kiểm tra luồng hỏi đáp đầu cuối hoạt động thông suốt. | TV1 + TV2 + TV3 | Hoàn thiện `golden_dataset.csv` phủ đều 6 nhóm tài liệu; chạy thử thành công luồng hỏi đáp cơ bản kèm trích dẫn nguồn. |

---

### Giai đoạn 2: Thử nghiệm mô hình và xây dựng Backend (29/12/2026 – 01/01/2027)
> **Mục tiêu giai đoạn:** Tìm ra sự kết hợp tốt nhất giữa phương pháp tìm kiếm và mô hình trả lời dựa trên số liệu thực nghiệm, đồng thời hoàn thành phần xử lý trung tâm (`FastAPI`), kiểm thử đơn vị và hệ thống theo dõi LLMOps.

| Thời gian | Công việc cụ thể | Người phụ trách | Kết quả cần đạt |
| :--- | :--- | :--- | :--- |
| **29/12** | **Thử nghiệm bước 1:** Chạy so sánh 4 phương pháp tìm kiếm (`BM25`, `Vietnamese-Bi-Encoder`, `BGE-M3`, `Google Embedding`) trên tập 30–35 câu hỏi trong `golden_dataset.csv`. | TV2 (TV1 phối hợp) | Ghi nhận đầy đủ độ chính xác tìm kiếm và tốc độ phản hồi lên `MLflow`, chọn ra 1–2 phương pháp tốt nhất. |
| **30/12** | - **Thử nghiệm bước 2:** Ghép bộ tìm kiếm tốt nhất ở bước 1 với 3 mô hình (`Gemini 2.5 Flash`, `Llama 3`, `Mistral`) để chấm điểm toàn diện bằng `Ragas`.<br>- **Khởi tạo máy chủ `FastAPI`:** Thiết kế cấu trúc dữ liệu vào/ra, bật kết nối với giao diện Web và xây dựng chức năng kiểm tra trạng thái hệ thống (`/health`). | TV2 + TV3 | Hoàn thành bảng so sánh trên `MLflow` và chốt cặp (Tìm kiếm + Mô hình trả lời) tối ưu; máy chủ `FastAPI` khởi chạy ổn định và kiểm tra được qua tài liệu API (`/docs`). |
| **31/12** | - Hoàn thiện các chức năng chính của `FastAPI`: nhận câu hỏi để trả lời kèm trích dẫn nguồn (`/chat`), tải thêm tài liệu mới để nạp trực tiếp vào kho (`/upload`) và liệt kê danh sách tài liệu (`/documents`).<br>- Viết bộ kiểm thử tự động cho phần làm sạch dữ liệu và các API của `FastAPI`. | TV3 + TV1 | Gọi thử thành công các API (`/chat`, `/upload`, `/documents`) trên `/docs`; bộ kiểm thử đơn vị chạy đạt toàn bộ các tình huống cơ bản. |
| **01/01** | Tạo hệ thống quản lý phiên bản câu lệnh (Prompt) trên `MLflow` và lưu lại lịch sử các câu hỏi, nguồn trích dẫn cùng thời gian phản hồi khi người dùng sử dụng. | TV2 + TV3 | Backend tự động lấy đúng phiên bản Prompt đang dùng (có bản dự phòng nội bộ) và ghi nhận đầy đủ lịch sử mỗi lượt hỏi đáp để theo dõi. |

---

### Giai đoạn 3: Hoàn thiện giao diện Web và đóng gói hệ thống (02/01 – 04/01/2027)
> **Mục tiêu giai đoạn:** Xây dựng giao diện Chatbot thân thiện bằng `React (Vite)` cho sinh viên sử dụng và đóng gói toàn bộ các thành phần để chạy ổn định chỉ bằng một câu lệnh.

| Thời gian | Công việc cụ thể | Người phụ trách | Kết quả cần đạt |
| :--- | :--- | :--- | :--- |
| **02/01** | Xây dựng giao diện web `React (Vite)`: khung chat hỏi đáp trực quan, phần bấm mở rộng để xem đoạn trích dẫn (tên file, số trang) và thanh công cụ tải lên file PDF/Word mới kèm danh sách tài liệu hiện có. | TV3 | Giao diện chạy mượt trên trình duyệt; khi tải thêm một tài liệu mới lên là có thể hỏi đáp ngay nội dung trong tài liệu đó. |
| **03/01** | - Viết kịch bản chạy đánh giá tự động qua dòng lệnh để khi thay đổi Prompt hoặc dữ liệu có thể kiểm tra lại chất lượng nhanh chóng.<br>- Đóng gói 4 thành phần (`Backend`, `Frontend`, `ChromaDB`, `MLflow`) bằng `Docker` và kết nối chung trong file `docker-compose.yml` có lưu trữ dữ liệu lâu dài. | TV2 + TV3 | Chạy lệnh đánh giá nhanh trên tập mẫu và đẩy kết quả lên `MLflow`; chạy lệnh `docker compose up --build` khởi động thành công cả 4 dịch vụ. |
| **04/01** | Thiết lập quy trình kiểm tra tự động trên `GitHub Actions` mỗi khi nhóm đẩy code mới lên (kiểm tra lỗi cú pháp Python/React, chạy kiểm thử đơn vị và thử đóng gói Docker). | TV3 | Hệ thống tự động kiểm tra và báo trạng thái thành công (màu xanh) trên GitHub. |

---

### Giai đoạn 4: Kiểm thử toàn diện và hoàn thiện báo cáo (05/01 – 06/01/2027)
> **Mục tiêu giai đoạn:** Đảm bảo hệ thống hoạt động ổn định trong mọi tình huống thực tế và hoàn tất toàn bộ tài liệu, biểu đồ phục vụ buổi bảo vệ.

| Thời gian | Công việc cụ thể | Người phụ trách | Kết quả cần đạt |
| :--- | :--- | :--- | :--- |
| **05/01** | - Cả nhóm cùng dùng thử và kiểm tra kỹ toàn bộ tính năng: hỏi nhiều chủ đề khác nhau, cố tình hỏi câu không có trong tài liệu để kiểm tra khả năng từ chối bịa đặt, thử tải file mới và kiểm tra giao diện `MLflow`.<br>- Xuất các bảng số liệu và biểu đồ so sánh từ `MLflow`; vẽ sơ đồ kiến trúc tổng thể hệ thống. | Cả nhóm | Sửa dứt điểm các lỗi phát sinh; có sẵn video chạy thử thành công để dự phòng trường hợp mất mạng lúc bảo vệ và đủ bộ biểu đồ, sơ đồ kiến trúc. |
| **06/01** | Hoàn thiện Báo cáo đồ án cuối môn, thiết kế Slide thuyết trình, tập dượt bảo vệ nhóm và rà soát toàn bộ hồ sơ bàn giao. | Cả nhóm | Hoàn thiện 100% mã nguồn và tài liệu (Kế hoạch, Báo cáo, Slide, Video demo), sẵn sàng nộp và bảo vệ đúng hạn vào ngày `06/01/2027`. |








