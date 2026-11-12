"""Hand-written personal and work memories with the questions that should find them.

Each item is (memory, [(query, kind)]). kind is:
  sem  - a paraphrase: no content word is shared with the memory
  lex  - an exact rare token (a path, an id, a name, a flag)
  mix  - a normal question that shares some words and needs some meaning

The corpus is small and written for this benchmark. It is not a public
benchmark; the numbers it gives are for comparing two retrieval settings on the
same data, not for claiming absolute quality.
"""

from __future__ import annotations

import random
from typing import List, Tuple

GOLD: List[Tuple[str, List[Tuple[str, str]]]] = [
    # --- personal facts and preferences
    ("Ashish flies IndiGo from Lucknow to Delhi every Monday and prefers the aisle seat",
     [("which airline does he usually take", "sem"), ("what seat does Ashish like on flights", "mix")]),
    ("Ashish is allergic to peanuts and carries an EpiPen in his backpack",
     [("any food he must avoid", "sem"), ("does Ashish carry an EpiPen", "mix")]),
    ("Dad's birthday is on 14 March and he likes Parle-G biscuits and old Kishore Kumar songs",
     [("when should I plan something for my father", "sem"), ("what does dad like to eat and listen to", "mix")]),
    ("The home wifi network is called BlueMango-5G and the router admin page is at 192.168.1.1",
     [("how do I reach the router settings", "sem"), ("BlueMango-5G", "lex")]),
    ("Ashish drinks black coffee without sugar, no milk, usually from the Blue Tokai beans",
     [("how does he take his caffeine", "sem"), ("Blue Tokai", "lex")]),
    ("His MacBook Air M1 has 8GB RAM and 256GB storage, bought in November 2022",
     [("what laptop does he own", "sem"), ("how much memory does the MacBook have", "mix")]),
    ("Ashish's PAN card number ends with 4F and his passport expires in August 2029",
     [("when does the travel document run out", "sem"), ("passport expiry", "mix")]),
    ("The landlord Mr. Verma wants rent paid by the 5th of every month by UPI to verma.rent@oksbi",
     [("how is the house payment made", "sem"), ("verma.rent@oksbi", "lex")]),
    ("Ashish goes to the gym at 6:30am on Monday, Wednesday and Friday, leg day is Wednesday",
     [("what is his workout routine", "sem"), ("when is leg day", "mix")]),
    ("His favourite restaurant in Lucknow is Tunday Kababi in Aminabad, he orders the galouti",
     [("where does he like to eat out in his city", "sem"), ("Tunday Kababi", "lex")]),
    ("Ashish's sister Neha lives in Pune and works at Infosys; her daughter Anaya turns 6 in June",
     [("who is his sibling and where is she", "sem"), ("Anaya birthday month", "mix")]),
    ("The car insurance renewal for the Swift is due on 22 January, policy number HDFC-ERGO-88231",
     [("when must the vehicle cover be renewed", "sem"), ("HDFC-ERGO-88231", "lex")]),
    ("Ashish prefers dark mode in every app and uses the JetBrains Mono font in his editor",
     [("what typeface does he code in", "sem"), ("does he like dark mode", "mix")]),
    ("He takes vitamin D3 60000 IU once a week on Sunday after breakfast",
     [("what supplement does he take weekly", "sem"), ("vitamin D3 dose", "mix")]),
    ("Ashish's Aadhaar is linked to the SBI account ending 7731 and the salary comes there on the last working day",
     [("which bank gets his pay", "sem"), ("account ending 7731", "lex")]),
    ("Grandma's recipe for kheer uses cardamom, saffron and slow-cooked full-fat milk with rice",
     [("how is the family rice pudding made", "sem"), ("saffron", "lex")]),
    ("Ashish dislikes phone calls and prefers WhatsApp voice notes for anything personal",
     [("how should I contact him casually", "sem"), ("does he like calls", "mix")]),
    ("The Bluetooth speaker is a JBL Flip 6 and it is paired to the study room desk",
     [("what portable audio device does he have", "sem"), ("JBL Flip 6", "lex")]),
    ("Ashish usually sleeps by 11:30pm and wakes at 6am; avoid scheduling anything before 7am",
     [("what time should I never ring him", "sem"), ("when does he wake up", "mix")]),
    ("His blood group is B positive and he donated blood last on 3 September at Apollo",
     [("what is his blood type", "sem"), ("last blood donation", "mix")]),
    # --- commands, paths, code
    ("Deploy the hub with ./scripts/ship_v2.sh --prod and then check the health page at /healthz",
     [("how do we release to production", "sem"), ("ship_v2.sh", "lex")]),
    ("To reset the local database run make db-reset; it drops ~/.chotu/state.sqlite and rebuilds it",
     [("how do I wipe and recreate the app storage", "sem"), ("make db-reset", "lex")]),
    ("The staging server is stg-hub-03.internal and SSH uses the key ~/.ssh/id_ed25519_chotu",
     [("how do I log in to the test environment", "sem"), ("stg-hub-03.internal", "lex")]),
    ("Run pytest -k test_recall_ranking -x to check the retrieval ordering after changing fusion",
     [("how do I verify search ordering still works", "sem"), ("test_recall_ranking", "lex")]),
    ("The Postgres connection string lives in the env var CHOTU_DB_URL and defaults to localhost:5433",
     [("where is the database address configured", "sem"), ("CHOTU_DB_URL", "lex")]),
    ("Use git rebase --onto main feature/old feature/new when the base branch has been squashed",
     [("how do I move a branch after the parent was squash merged", "sem"), ("rebase --onto", "lex")]),
    ("The nightly job backup_notes.py writes tarballs to /Volumes/Backup/notes and keeps seven days",
     [("how long are note archives retained", "sem"), ("backup_notes.py", "lex")]),
    ("Set OMP_NUM_THREADS=4 before running the ONNX embedder or the fan spins up on the M1",
     [("why is the laptop loud when embedding", "sem"), ("OMP_NUM_THREADS", "lex")]),
    ("The Redis cache for sessions listens on port 6380 and the key prefix is sess:v3:",
     [("which port does the session store use", "sem"), ("sess:v3:", "lex")]),
    ("Kubernetes namespace for the voice agent is voice-prod and the deployment is called vagent-api",
     [("where does the speech assistant run in the cluster", "sem"), ("vagent-api", "lex")]),
    ("Homebrew packages I always install: ripgrep, fd, jq, gh, uv and ffmpeg",
     [("which command line tools does he set up on a new Mac", "sem"), ("ripgrep", "lex")]),
    ("The Python virtualenv for the hub is ~/venvs/chotu312 built with uv venv --python 3.12",
     [("where is the interpreter environment for the app", "sem"), ("chotu312", "lex")]),
    ("Run npm run build:dashboard in apps/dashboard, the output goes to apps/dashboard/dist",
     [("how do I compile the web UI", "sem"), ("build:dashboard", "lex")]),
    ("The Sentry DSN for the iOS app is stored in 1Password under Sankhya / Mobile / Sentry",
     [("where are crash reporting credentials kept", "sem"), ("1Password", "lex")]),
    ("Error E_ZVEC_LOCK means another process holds the collection lock; kill the stale chotu-hub pid",
     [("what to do when the vector database is locked", "sem"), ("E_ZVEC_LOCK", "lex")]),
    # --- people and contacts
    ("Priya Nair is the design lead at Sankhya, her email is priya@sankhya.example and she is in Bengaluru",
     [("who runs product design", "sem"), ("priya@sankhya.example", "lex")]),
    ("Rahul Mehta from Razorpay handles our payment disputes, call him on 98765 43210 between 11 and 5",
     [("who do I contact about a chargeback", "sem"), ("Rahul Mehta", "lex")]),
    ("Dr. Anjali Rao is the family dentist at Smile Care, Gomti Nagar, appointments on Saturdays only",
     [("which doctor looks after the teeth", "sem"), ("Smile Care", "lex")]),
    ("Our CA is Suresh Agarwal, he files the GST return by the 20th of each month",
     [("who handles the company tax filing", "sem"), ("Suresh Agarwal", "lex")]),
    ("Karan from the Delhi investor group asked for a 10 slide deck before the 18th and prefers PDF",
     [("what does the backer want to see and when", "sem"), ("Karan", "lex")]),
    ("Meera is the new intern from IIIT Lucknow, she starts on 2 December and sits next to the window",
     [("who is joining us as a trainee", "sem"), ("IIIT Lucknow", "lex")]),
    ("The electrician Ramesh (9450012345) fixed the study room wiring in October, charged 1800 rupees",
     [("who did the home electrical work", "sem"), ("9450012345", "lex")]),
    ("Aunt Sunita in Kanpur sends mango pickle every summer; call her before Diwali",
     [("which relative sends food parcels", "sem"), ("Sunita", "lex")]),
    ("Vikram is the Kubernetes consultant, billing 6000 rupees per hour, available Tuesdays",
     [("who is the contractor for cluster problems", "sem"), ("Vikram", "lex")]),
    ("School friend Arjun runs a bakery called Crumb & Co in Hazratganj and gives a 20 percent discount",
     [("who owns a cake shop he knows", "sem"), ("Crumb & Co", "lex")]),
    # --- schedule, dates, money
    ("The product review meeting is every Thursday at 4pm IST in the Mahanagar conference room",
     [("when do we look at the roadmap each week", "sem"), ("Thursday meeting room", "mix")]),
    ("Ashish's flight to Bengaluru on 21 November is IndiGo 6E 2087, departs 7:40am from Lucknow",
     [("when does he leave for the southern trip", "sem"), ("6E 2087", "lex")]),
    ("The lease renewal for the Gomti Nagar flat is due on 3 March and the rent goes up by 8 percent",
     [("when must the apartment agreement be extended", "sem"), ("rent goes up", "mix")]),
    ("Quarterly advance tax instalment is due 15 December; last time paid 42000 rupees",
     [("what government payment is coming in winter", "sem"), ("advance tax", "mix")]),
    ("Standup is at 10:15am daily on Google Meet, the link is meet.google.com/abc-defg-hij",
     [("how do I join the morning team sync", "sem"), ("abc-defg-hij", "lex")]),
    ("The AWS bill this month was 184 dollars, mostly S3 and the NAT gateway",
     [("how much did cloud hosting cost recently", "sem"), ("NAT gateway", "lex")]),
    ("Demo day is 19 December at 11am at IIM Lucknow, the booth number is B14",
     [("where is the startup showcase", "sem"), ("booth B14", "mix")]),
    ("Health insurance Niva Bupa renews in July, premium 18500 rupees for the family floater",
     [("how much is the medical cover per year", "sem"), ("Niva Bupa", "lex")]),
    ("The domain chotu.example renews on 9 May through Namecheap; auto renew is off",
     [("when does the website name expire", "sem"), ("Namecheap", "lex")]),
    ("Salary review conversation with the founders happens in April, target is a 20 percent raise",
     [("when is the pay discussion", "sem"), ("20 percent raise", "mix")]),
    # --- projects and decisions
    ("We decided to use EmbeddingGemma on ONNX for local embeddings because it needs no API key and fits 8GB",
     [("why did we pick the on-device vector model", "sem"), ("EmbeddingGemma", "lex")]),
    ("Chotu must run on an M1 MacBook with 8GB RAM, so only one local model may be resident at a time",
     [("what hardware limits do we design for", "sem"), ("M1 8GB", "mix")]),
    ("The launch checklist: privacy policy live, Apple notarization done, Sparkle update feed signed",
     [("what must be ready before shipping the Mac app", "sem"), ("Sparkle", "lex")]),
    ("Decision on 12 October: drop the hosted reranker, keep the BM25 keyword boost for exact matches",
     [("what did we conclude about ranking vendors", "sem"), ("hosted reranker", "mix")]),
    ("The pricing experiment shows 499 rupees per month converts better than 799 for students",
     [("what subscription cost works best for learners", "sem"), ("499 rupees", "mix")]),
    ("Bug 4412: the PDF surface crashed when a page had an embedded font with a null name table",
     [("why did the document viewer fall over", "sem"), ("Bug 4412", "lex")]),
    ("The onboarding flow asks for microphone permission first, then accessibility, then screen recording",
     [("in what order are macOS permissions requested", "sem"), ("accessibility", "lex")]),
    ("Voice latency budget: STT 300ms, planning 400ms, TTS first audio 250ms, total under 1 second",
     [("how fast must spoken replies start", "sem"), ("TTS first audio", "lex")]),
    ("Competitor Mike OSS is AGPL licensed so we copy ideas only and never its code",
     [("what is the rule about the open source legal assistant repo", "sem"), ("AGPL", "lex")]),
    ("Zvec 0.8.1 has Apple Silicon wheels, FTS since 0.5.0 and RRF fusion built into query()",
     [("does the vector database support M1 Macs", "sem"), ("RRF fusion", "lex")]),
    # --- misc everyday
    ("Parking at the office is on level B2, slot 47, the gate code is 3391",
     [("where does he leave the car at work", "sem"), ("gate code", "mix")]),
    ("Grocery list staples: toor dal, basmati rice, amul butter, eggs, spinach and green chillies",
     [("what do we usually buy at the market", "sem"), ("toor dal", "lex")]),
    ("The washing machine is a LG 7kg front loader, warranty ends 14 February, service call 1800-315-9999",
     [("who do I ring when the appliance breaks", "sem"), ("LG 7kg", "lex")]),
    ("Netflix and Spotify are shared with Neha; Ashish pays Spotify Family 179 rupees on the 12th",
     [("which subscriptions does he split with his sister", "sem"), ("Spotify Family", "lex")]),
    ("Ashish's running shoes are Nike Pegasus 40 size 9, bought from the Decathlon Gomti Nagar store",
     [("what footwear does he jog in", "sem"), ("Pegasus", "lex")]),
    ("Emergency contact is Neha at 98100 00123; blood group and allergies are on his lock screen",
     [("who do we call if something happens to him", "sem"), ("98100 00123", "lex")]),
    ("The Kindle Paperwhite has the books Deep Work, Atomic Habits and The Psychology of Money queued",
     [("what is he reading", "sem"), ("Atomic Habits", "lex")]),
    ("Weekend plan: Saturday morning badminton at the Gomti Nagar club, Sunday call with parents at 11",
     [("what does his usual weekend look like", "sem"), ("badminton", "lex")]),
    ("Tea at the office is made by Ramu bhaiya at 4:30pm, no sugar for Ashish, extra ginger",
     [("how does he want his afternoon chai", "sem"), ("Ramu", "lex")]),
    ("Library card at Amir-ud-daula library expires 31 March, renewal fee 200 rupees",
     [("when does the reading membership lapse", "sem"), ("Amir-ud-daula", "lex")]),
]


_FIRST = ["Aarav", "Diya", "Kabir", "Ishita", "Rohan", "Tanvi", "Yash", "Mira", "Dev", "Sana", "Nikhil", "Pooja", "Omar", "Leela", "Harsh"]
_PLACES = ["Noida", "Jaipur", "Indore", "Chennai", "Kochi", "Bhopal", "Pune", "Surat", "Patna", "Nagpur", "Mysuru", "Agra"]
_THINGS = [
    "meeting about the {topic} at {hour}",
    "{name} asked to move the {topic} review to {day}",
    "{name} from {place} sent the {topic} notes",
    "reminder: finish the {topic} draft before {day}",
    "{name} mentioned the {topic} is blocked on legal",
    "lunch with {name} near {place} on {day}",
    "{topic} cost came to {amount} rupees, paid by card",
    "{name} will share the {topic} numbers after {day}",
    "ticket to {place} booked for {day}, return the day after",
    "call {name} about the {topic}, they prefer mornings",
]
_TOPICS = ["roadmap", "invoice", "hiring plan", "onboarding", "budget", "logo", "release notes", "support backlog",
           "vendor contract", "travel claim", "newsletter", "analytics", "security audit", "survey", "training deck"]
_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "next week", "end of month"]


def distractors(n: int, seed: int = 7) -> List[str]:
    """Plausible everyday notes that none of the questions are about."""
    rng = random.Random(seed)
    out: List[str] = []
    for _ in range(n):
        out.append(
            rng.choice(_THINGS).format(
                name=rng.choice(_FIRST),
                place=rng.choice(_PLACES),
                topic=rng.choice(_TOPICS),
                day=rng.choice(_DAYS),
                hour=f"{rng.randint(9, 18)}:{rng.choice(['00', '30'])}",
                amount=rng.randint(300, 9000),
            )
        )
    return out
