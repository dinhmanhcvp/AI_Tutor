import Link from "next/link";

const PAGES = [
  { href: "/stage?demo=1", name: "Xem buổi mẫu", note: "Sân khấu tự chạy một câu, không cần máy chủ." },
  { href: "/stage", name: "Sân khấu", note: "Trang đưa vào OBS. Chờ đến khi buổi phát bắt đầu." },
  { href: "/studio", name: "Bàn điều khiển", note: "Bắt đầu, tạm dừng, duyệt câu hỏi. Cần máy chủ và mã studio." },
  { href: "/check?problem_id=math9_sqrt_01", name: "Bài thử 3 câu", note: "Trang học sinh mở bằng điện thoại. Cần máy chủ." },
];

export default function Home() {
  return (
    <main className="mx-auto max-w-xl px-5 py-12">
      <h1 className="text-3xl font-bold">Lớp học săn bẫy đề thi</h1>
      <ul className="mt-6 border-t-2 border-ink">
        {PAGES.map((p) => (
          <li key={p.href} className="border-b border-ink/25">
            <Link href={p.href} className="block py-4 hover:bg-marker focus-visible:bg-marker">
              <span className="text-xl font-bold underline underline-offset-4">{p.name}</span>
              <span className="mt-1 block text-soft">{p.note}</span>
            </Link>
          </li>
        ))}
      </ul>
    </main>
  );
}
