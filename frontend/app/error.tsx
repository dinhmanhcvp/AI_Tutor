"use client";

/** Any page that breaks: say it in Vietnamese and give one way forward. The server keeps the lesson running. */
export default function PageError() {
  return (
    <main className="mx-auto max-w-lg px-5 py-16" role="alert">
      <h1 className="text-2xl font-bold">Trang này vừa gặp trục trặc</h1>
      <p className="mt-2">Nếu đang phát, buổi học vẫn chạy trên máy chủ. Tải lại trang để tiếp tục.</p>
      <button type="button" onClick={() => location.reload()} className="mt-5 min-h-11 rounded bg-ink px-5 font-bold text-white">
        Tải lại trang
      </button>
    </main>
  );
}
