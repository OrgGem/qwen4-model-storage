# Đóng gói Qwen4 trên GitHub Actions

Workflow **Package Qwen4 for GHCR** tải hai shard `UD-IQ2_XS` và
`mmproj-F16.gguf` từ [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
Các image OCI chỉ chứa dữ liệu và giấy phép của model. Máy chạy inference vẫn dùng
Dockerfile và volume `/models` có sẵn trong repo.

Khi đẩy thay đổi workflow hoặc script, job `check-source` chỉ kiểm tra metadata,
giấy phép, header GGUF và 1 KiB ở mỗi đầu file. Nếu commit cuối thay đổi workflow
hoặc script có `[verify-model]` trong thông điệp, job còn tải đủ model, tạo và kiểm tra
từng image OCI trên đĩa tạm của runner. Chỉ **Run workflow** mới ghi vào GHCR.

## Chạy trên GitHub

1. Đưa workflow lên nhánh mặc định. Trong **Actions → Package Qwen4 for GHCR → Run workflow**,
   chọn `main` và nhập `revision` của Hugging Face (mặc định `main`, hoặc SHA đầy đủ).
2. Giữ `part_mb=4800` cho tối đa 4,8 GB dữ liệu mỗi image. Nếu đường truyền chậm khiến
   GHCR hết thời gian upload, chạy lại với `part_mb=2000`. Tổng dung lượng của model
   vẫn giữ nguyên. Chọn kích thước khác sẽ tạo bộ tag khác.
3. Sao chép lệnh `restore` trong **Summary** sau khi job thành công.

Runner dùng `GITHUB_TOKEN` với `packages: write`. Nếu package đã tồn tại, cấp quyền
ghi cho repo trong **Package settings → Manage Actions access**. Kiểm tra quyền truy cập
và chi phí lưu trữ của package trên GHCR trước khi chia sẻ.

Mỗi lần chạy ghim một commit Hugging Face. Runner tải theo HTTP Range, xử lý tuần tự
và dùng khoảng hai lần kích thước một phần làm đĩa tạm. Workflow không đưa file model
vào Git, Actions cache hay artifacts. Trong `ghcr.io/orggem/qwen4-model-storage/model`:

- Tag `ud-iq2-xs-<sha12>-4800mb-f1-p001` là phần đầu của shard thứ nhất.
  `f2` là shard thứ hai, `f3` là projector. Mỗi tag trỏ đến một image riêng.
- Tag `ud-iq2-xs-<sha12>-4800mb` chứa `manifest.json` với thứ tự, digest image,
  độ dài và SHA-256. Tag này chỉ được đẩy sau khi cả ba file khớp SHA-256 của Hugging Face.
  Job lỗi có thể để lại tag của các phần đã tải lên. Giữ tất cả các tag mà manifest cần.

## Ghép lại trên máy đích

Cần Python 3.10+, [ORAS 1.3.0](https://oras.land/docs/installation/), quyền ghi thư mục
model và đủ dung lượng cho model cùng một layer tạm. Với package riêng tư, chạy
`oras login ghcr.io` bằng tài khoản có quyền đọc package. Chạy ở thư mục gốc repo.

```bash
# Dùng digest chính xác từ Summary của GitHub Actions thay cho SHA256_INDEX.
python3 scripts/model_images.py restore \
  ghcr.io/orggem/qwen4-model-storage/model@sha256:SHA256_INDEX \
  /mnt/nvme/models/Qwen4-35B-A3B
```

Lệnh kiểm tra digest và SHA-256, giữ nguyên hai shard GGUF và projector theo đường
dẫn Compose. Chạy lại sẽ bỏ qua file đã khớp và dừng nếu file có sẵn khác nội dung.
Có thể đặt `TMPDIR` ở ổ đĩa còn trống ít nhất 5 GB để chứa layer tạm.

Trên máy NVIDIA đã cài Docker Compose và NVIDIA Container Toolkit, dùng SHA đầy đủ
để Git có thể fetch đúng commit llama.cpp trong Dockerfile.

```bash
LLAMA_CPP_REF=88405c1afe4557e6e90e078650d94d61a3a568aa docker compose up -d --build
docker compose ps
curl -fsS http://127.0.0.1:8080/health
```

Chờ model nạp xong và kiểm tra trạng thái `ok`. Giới hạn truy cập các cổng 8080/8081
ở mạng tin cậy vì cấu hình Studio mặc định không yêu cầu xác thực.
