// 사이트 전체에서 쓰는 정적 콘텐츠. 프로젝트/노트는 src/content/ 의 마크다운으로 관리.
// 한국어(ko)와 영어(en) 두 벌. 페이지에서는 content(lang) 으로 가져온다.
import type { Lang } from "./i18n";
export const site = {
  name: "안준영",
  nameEn: "Junyeong Ahn",
  tagline: "문제를 정의하고, 데이터로 풀고, 서비스로 만듭니다",
  description:
    "안준영(Junyeong Ahn) 포트폴리오. 부산대학교 정보컴퓨터공학부. LLM 파인튜닝, 공공데이터 분석, 게임 AI, 브라우저 확장까지 — 모델과 배포 사이 어디든.",
  email: "jyahn.it@gmail.com",
  github: "https://github.com/ahnjun0",
  solvedac: "https://solved.ac/ahnjun0",
  callsign: "6K5EHL",
  location: "Busan, Korea",
  cv: "", // CV PDF가 준비되면 "/files/cv.pdf" 로. 비어 있으면 링크 숨김
};

export const hero = {
  greeting: "안녕하세요 👋",
  lead: "문제를 정의하고, 데이터로 풀고, 서비스로 만듭니다.",
  sub: "부산대학교 정보컴퓨터공학부 3학년. AI와 풀스택 사이에서 일합니다.",
};

export const about = {
  paragraphs: [
    "**LLM 파인튜닝**부터 **공공데이터 분석**, **게임 AI**, **브라우저 확장**까지. 모델 한 층에 머무르기보다, 문제를 정의하는 일부터 배포해서 쓰이게 하는 일까지 전부 해보는 쪽을 택해 왔습니다.",
    "2022년 학부 AI 대회 금상 두 개로 시작했고, 국방통합데이터센터에서 보안관제·체계관제를 맡았습니다. 2026년 복학 후 KAIST 몰입캠프, AID 회장, 카카오테크캠퍼스를 연달아 지나왔고, 제5회 대학 연합 아주 소중한 딥러닝 챌린지에서는 개인전 3등(전체 7위)으로 입상했습니다. 2026년 10월부터는 네이버클라우드에서 HyperCLOVA X 학습 데이터를 설계하고 합성하는 인턴으로 일하고 있습니다.",
  ],
  skills: ["Python", "PyTorch", "LoRA / vLLM", "Django", "FastAPI", "TypeScript", "Docker", "LiveKit", "Chrome Extension"],
};

export type Experience = {
  title: string; org: string; range: string; now?: boolean; bullets?: string[]; link?: string;
};
export const experience: Experience[] = [
  {
    title: "네이버클라우드 · HyperCLOVA X", org: "학습 데이터 설계 및 합성 · 체험형 인턴", range: "2026.10 – 현재", now: true,
    bullets: ["LLM 학습 데이터 설계·합성·품질 검증 (2027.01까지, 성남)"],
  },
  {
    title: "카카오테크캠퍼스 4기 · IRYA", org: "PM · 인프라 · 백엔드", range: "2026.05 – 2026.10", link: "https://github.com/kakaotechcampus-4/ktc4-pusan-1",
    bullets: ["AI 화상면접 지원 서비스의 LiveKit 자체 호스팅, Caddy HTTPS, 배포 파이프라인 담당. 10월 인턴 입과로 팀 인계"],
  },
  {
    title: "AID 부산대 AI 동아리", org: "회장", range: "2026.03 – 2026.08", link: "https://github.com/PNU-AID",
    bullets: [
      "회원 40여 명 운영, 세미나 기획·발표, 연구소 견학·홈커밍데이 주최",
      "공식 웹사이트와 대회 자동채점·리더보드 시스템 구축 (Django, PostgreSQL, Docker)",
    ],
  },
  {
    title: "KAIST 몰입캠프", org: "4주 4프로젝트", range: "2026.01 – 2026.02",
    bullets: [
      "CallCops — 전화망(8kHz) 실시간 오디오 워터마킹 모델 설계·학습",
      "Roomie 프론트엔드, KaHook! (Three.js 파티 게임), Momento (React Native + NestJS)",
    ],
  },
  { title: "대한민국 육군 · 국방통합데이터센터(DIDC)", org: "관제병 · 보안관제·체계관제 · SIEM 기반 보안 이벤트 모니터링 및 1차 분석", range: "2024.03 – 2025.09" },
  {
    title: "밑바닥부터 시작하는 딥러닝 스터디", org: "운영 · AID", range: "2023.03 – 2023.05", link: "https://github.com/Deep-Learning-from-Scratch-1",
    bullets: ["2주 1회 스터디 조직·운영, 챕터별 노트를 블로그에 기록 (→ Notes)"],
  },
  { title: "부산대학교 정보컴퓨터공학부", org: "학사 · 3학년", range: "2022.03 – 현재" },
];

export type Award = {
  year: string; name: string; org: string; result: string; soft?: boolean; link?: string;
};
export const awards: Award[] = [
  { year: "2026", name: "2026 CSE TECHWEEK 자율 이동 로봇 기반 Search & Rescue 해커톤 대회", org: "부산대학교 정보컴퓨터공학부", result: "3등", link: "https://github.com/ahnjun0/pnu-techweek26-apple-rescue" },
  { year: "2026", name: "제5회 대학 연합 아주 소중한 딥러닝 챌린지", org: "아주대학교 SW중심대학사업단 · AI융합교육원 · 개인전 7위", result: "3등 (아주대학교 사업단장상)", link: "https://www.ajou.ac.kr/aiedu/swuniv/swimpact-program03.do" },
  { year: "2026", name: "제3회 천문우주 AI 경진대회", org: "한국천문연구원 · KAIST", result: "화성상 (5위)", link: "https://spaceai.kasi.re.kr/kor/c-track.php" },
  { year: "2026", name: "제3회 DIVE 2026 부산시설공단 X 윌체어 트랙", org: "부산광역시 · 부산테크노파크", result: "3등 (부산테크노파크원장상)", link: "https://www.dxchallenge.co.kr/dive-2026" },
  { year: "2026", name: "AI TOP 100 (CAMPUS)", org: "카카오임팩트 · 브라이언임팩트", result: "Finalist (100인)", link: "https://www.kakaocorp.com/page/detail/11978" },
  { year: "2026", name: "2026학년도 1학기 독서토론대회", org: "부산대학교 교양교육원 · 주제도서 『AI는 인간을 먹고 자란다』", result: "대상 (총장상)", soft: true, link: "https://www.pusan.ac.kr/kor/CMS/Board/Board.do?mCode=MN109&mode=view&board_seq=1509338" },
  { year: "2026", name: "AID AI Challenge — 루미큐브 에이전트 제출", org: "AID", result: "최우수상" },
  { year: "2024", name: "제23회 병영문학상 시 부문", org: "대한민국 국방부", result: "입선", soft: true, link: "https://www.mndculture.co.kr/" },
  { year: "2023", name: "제1회 건국대학교 해커톤 경진대회", org: "건국대학교 SW중심대학사업단", result: "우수상", link: "https://github.com/Hackaton-Warriors/2023-Konkuk-Univ-HACKATON" },
  { year: "2023", name: "2023년 부산대학교 프로그래밍 대회 CodeRace-Beginner", org: "부산대학교 정보컴퓨터공학부", result: "은상" },
  { year: "2022", name: "PNU Landmark Classification Challenge", org: "부산대학교 정보컴퓨터공학부 · PNU CSE TECH WEEK 2022", result: "금상 (1위)", link: "https://github.com/PNUCSE/2022_DLC_LandmarkClassification" },
  { year: "2022", name: "PNU AI-based Art Generation Contest", org: "부산대학교 정보컴퓨터공학부 · PNU CSE TECH WEEK 2022", result: "금상 (1위)", link: "https://docs.google.com/document/d/1SozR4Z0wgjDETKGn1pL6tL54vaDsehVZOZ_-pacU_6o/edit" },
  { year: "2022", name: "2022 부산 코딩경진대회 대학부", org: "동명대학교 SW중심대학사업단", result: "동상", link: "https://sw-contest.goorm.io/assessment/32269/2022-%EB%B6%80%EC%82%B0%EC%BD%94%EB%94%A9%EA%B2%BD%EC%A7%84%EB%8C%80%ED%9A%8C" },
  { year: "2019", name: "제1회 인공지능기반 청소년캠프 [더 나은 부산 만들기]", org: "부산광역시교육청", result: "최우수상" },
];

export const certifications = ["PCCE Lv.3", "육상무선통신사", "무인동력비행장치 4종"];
export const beyond = ["📡 HAM 6K5EHL", "NOAA 위성 수신", "등산", "드론", "차량 수리"];


// ---------------- English ----------------
export const siteEn = {
  ...site,
  name: "Junyeong Ahn",
  tagline: "I define problems, solve them with data, and ship them as services",
  description:
    "Portfolio of Junyeong Ahn — Computer Science undergraduate at Pusan National University. LLM fine-tuning, public-data pipelines, game AI, browser extensions: anywhere between the model and the deployment.",
};

export const heroEn = {
  greeting: "Hello 👋",
  lead: "I define problems, solve them with data, and ship them as services.",
  sub: "Third-year Computer Science student at Pusan National University, working between AI and full-stack.",
};

export const aboutEn = {
  paragraphs: [
    "From **LLM fine-tuning** to **public-data analysis**, **game AI**, and **browser extensions**. Rather than staying in one layer, I've chosen to do the whole thing — from defining the problem to shipping something people actually use.",
    "I started by winning two undergraduate AI contests in 2022, then handled security and systems monitoring at the Defense Integrated Data Center during military service. Since returning in 2026 I've gone through KAIST Madcamp, a term as president of AID, and Kakao Tech Campus, and placed 7th overall (solo) at 제5회 대학 연합 아주 소중한 딥러닝 챌린지, a deep learning contest across six Korean universities. Since October 2026 I've been an intern at NAVER Cloud, designing and synthesizing training data for HyperCLOVA X.",
  ],
  skills: about.skills,
};

export const experienceEn: Experience[] = [
  {
    title: "NAVER Cloud · HyperCLOVA X", org: "Training Data Design & Synthesis · Intern", range: "Oct 2026 – present", now: true,
    bullets: ["Training data for an LLM: dataset design, synthetic data generation, quality validation (through Jan 2027, Seongnam)."],
  },
  {
    title: "Kakao Tech Campus, 4th cohort · IRYA", org: "PM · Infrastructure · Backend", range: "May 2026 – Oct 2026", link: "https://github.com/kakaotechcampus-4/ktc4-pusan-1",
    bullets: ["AI mock video-interview service. Self-hosted LiveKit, Caddy with automatic HTTPS, deployment pipeline. Handed over in Oct 2026 to start the internship."],
  },
  {
    title: "AID — Pusan National University AI Club", org: "President", range: "Mar 2026 – Aug 2026", link: "https://github.com/PNU-AID",
    bullets: [
      "40+ members. Ran seminars (frequent presenter), a research-lab visit, and the homecoming event.",
      "Built the official website with a competition auto-grading and leaderboard system (Django, PostgreSQL, Docker).",
    ],
  },
  {
    title: "KAIST Madcamp", org: "4 projects in 4 weeks", range: "Jan 2026 – Feb 2026",
    bullets: [
      "CallCops — designed and trained a real-time audio watermarking model for 8 kHz telephony",
      "Roomie frontend, KaHook! (Three.js party game), Momento (React Native + NestJS)",
    ],
  },
  { title: "Republic of Korea Army · Defense Integrated Data Center (DIDC)", org: "Security & systems monitoring operator · SIEM-based security event monitoring and triage", range: "Mar 2024 – Sep 2025" },
  {
    title: "\"Deep Learning from Scratch\" study group", org: "Organizer · AID", range: "Mar 2023 – May 2023", link: "https://github.com/Deep-Learning-from-Scratch-1",
    bullets: ["Organized a bi-weekly study group and published chapter notes on my blog (→ Notes)"],
  },
  { title: "Pusan National University, Computer Science and Engineering", org: "B.S. · 3rd year", range: "Mar 2022 – present" },
];

export const awardsEn: Award[] = [
  { year: "2026", name: "2026 CSE TECHWEEK 자율 이동 로봇 기반 Search & Rescue 해커톤 대회", org: "Pusan National University · autonomous robot hackathon, team of 3", result: "3등 (3rd place)", link: "https://github.com/ahnjun0/pnu-techweek26-apple-rescue" },
  { year: "2026", name: "제5회 대학 연합 아주 소중한 딥러닝 챌린지", org: "Ajou University · LLM fine-tuning contest across six universities, solo", result: "3등 (7th overall)", link: "https://www.ajou.ac.kr/aiedu/swuniv/swimpact-program03.do" },
  { year: "2026", name: "KASI–KAIST Astronomy & Space AI Challenge", org: "KASI · KAIST", result: "화성상 (5th place)", link: "https://spaceai.kasi.re.kr/eng/" },
  { year: "2026", name: "제3회 DIVE 2026 부산시설공단 X 윌체어 트랙", org: "Busan Metropolitan City · Busan Technopark · data hackathon", result: "3등 (3rd in track)", link: "https://www.dxchallenge.co.kr/dive-2026" },
  { year: "2026", name: "AI TOP 100 (CAMPUS)", org: "Kakao Impact · Brian Impact", result: "Finalist (top 100)", link: "https://www.kakaocorp.com/page/detail/12001?lang=ENG" },
  { year: "2026", name: "2026학년도 1학기 독서토론대회", org: "Pusan National University · team debate on the book Feeding the Machine", result: "대상 (1st place)", soft: true, link: "https://www.pusan.ac.kr/kor/CMS/Board/Board.do?mCode=MN109&mode=view&board_seq=1509338" },
  { year: "2026", name: "AID AI Challenge — Rummikub agent submission", org: "AID", result: "최우수상" },
  { year: "2024", name: "제23회 병영문학상 시 부문", org: "Ministry of National Defense, Republic of Korea · poetry", result: "입선", soft: true, link: "https://www.mndculture.co.kr/" },
  { year: "2023", name: "제1회 건국대학교 해커톤 경진대회", org: "Konkuk University · news summarization service, team of 4", result: "우수상", link: "https://github.com/Hackaton-Warriors/2023-Konkuk-Univ-HACKATON" },
  { year: "2023", name: "2023년 부산대학교 프로그래밍 대회 CodeRace-Beginner", org: "Pusan National University · programming contest", result: "은상" },
  { year: "2022", name: "PNU Landmark Classification Challenge", org: "Pusan National University · PNU CSE TECH WEEK 2022", result: "금상 (1st place)", link: "https://github.com/PNUCSE/2022_DLC_LandmarkClassification" },
  { year: "2022", name: "PNU AI-based Art Generation Contest", org: "Pusan National University · PNU CSE TECH WEEK 2022", result: "금상 (1st place)", link: "https://docs.google.com/document/d/1SozR4Z0wgjDETKGn1pL6tL54vaDsehVZOZ_-pacU_6o/edit" },
  { year: "2022", name: "2022 부산 코딩경진대회 대학부", org: "Tongmyong University · coding contest, university division", result: "동상", link: "https://sw-contest.goorm.io/assessment/32269/2022-%EB%B6%80%EC%82%B0%EC%BD%94%EB%94%A9%EA%B2%BD%EC%A7%84%EB%8C%80%ED%9A%8C" },
  { year: "2019", name: "제1회 인공지능기반 청소년캠프 [더 나은 부산 만들기]", org: "Busan Metropolitan City Office of Education · high-school AI camp", result: "최우수상" },
];

export const certificationsEn = ["PCCE Lv.3", "Land Radio Telecommunication Operator", "UAV Pilot (Class 4)"];
export const beyondEn = ["📡 HAM 6K5EHL", "NOAA satellite reception", "Hiking", "Drones", "Car repair"];

export function content(lang: Lang) {
  return lang === "en"
    ? { site: siteEn, hero: heroEn, about: aboutEn, experience: experienceEn, awards: awardsEn, certifications: certificationsEn, beyond: beyondEn }
    : { site, hero, about, experience, awards, certifications, beyond };
}
