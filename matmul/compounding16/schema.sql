CREATE TABLE IF NOT EXISTS programs(
 seq INTEGER PRIMARY KEY, sha TEXT UNIQUE NOT NULL, ts REAL NOT NULL, kind TEXT NOT NULL,
 parent TEXT REFERENCES programs(sha), lane TEXT NOT NULL, note TEXT NOT NULL,
 score INTEGER NOT NULL, operations TEXT NOT NULL, costs TEXT NOT NULL,
 peak INTEGER NOT NULL, depth INTEGER NOT NULL, ir BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS by_score ON programs(score,seq);
CREATE INDEX IF NOT EXISTS by_recent_score ON programs(score,seq DESC);
CREATE INDEX IF NOT EXISTS scores_by_hash ON programs(sha,score);
CREATE INDEX IF NOT EXISTS by_kind ON programs(kind);
CREATE INDEX IF NOT EXISTS by_parent ON programs(parent);
CREATE TABLE IF NOT EXISTS attempts(
 seq INTEGER PRIMARY KEY,ts REAL NOT NULL,kind TEXT NOT NULL,parent TEXT REFERENCES programs(sha),
 lane TEXT NOT NULL,note TEXT NOT NULL,status TEXT NOT NULL,child TEXT REFERENCES programs(sha),
 seconds REAL,verify_s REAL NOT NULL,error TEXT);
CREATE INDEX IF NOT EXISTS by_lane ON attempts(lane,seq);
CREATE TABLE IF NOT EXISTS briefs(
 seq INTEGER PRIMARY KEY,ts REAL NOT NULL,lane TEXT NOT NULL,status TEXT NOT NULL,
 parent TEXT REFERENCES programs(sha),note TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS notes_by_lane ON briefs(lane,seq);
CREATE TABLE IF NOT EXISTS sections(
 child TEXT REFERENCES programs(sha), part INTEGER NOT NULL,
 donor TEXT NOT NULL REFERENCES programs(sha), first INTEGER NOT NULL, stop INTEGER NOT NULL,
 PRIMARY KEY(child,part), CHECK(first>=0 AND stop>first));
CREATE TABLE IF NOT EXISTS mixtures(
 child TEXT PRIMARY KEY NOT NULL REFERENCES programs(sha),
 donor0 TEXT NOT NULL REFERENCES programs(sha), donor1 TEXT NOT NULL REFERENCES programs(sha),
 alignment INTEGER NOT NULL CHECK(alignment BETWEEN 0 AND 3),
 rotation INTEGER NOT NULL CHECK(rotation BETWEEN 0 AND 767),
 picked TEXT NOT NULL CHECK(length(picked)=768 AND picked NOT GLOB '*[^01]*'),
 CHECK(child!=donor0 AND child!=donor1 AND donor0!=donor1));
CREATE TABLE IF NOT EXISTS fusions(
 child TEXT PRIMARY KEY NOT NULL REFERENCES programs(sha),
 alignment INTEGER NOT NULL CHECK(alignment BETWEEN 0 AND 15),
 choices TEXT NOT NULL CHECK(length(choices)>=8448),
 changes TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS fusion_sources(
 child TEXT NOT NULL REFERENCES fusions(child),
 part INTEGER NOT NULL CHECK(part BETWEEN 0 AND 25),
 donor TEXT NOT NULL REFERENCES programs(sha),
 PRIMARY KEY(child,part), UNIQUE(child,donor), CHECK(child!=donor));
