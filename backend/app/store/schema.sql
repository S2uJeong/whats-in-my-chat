CREATE TABLE IF NOT EXISTS conversations (
  id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, room_name TEXT, source_type TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'ready', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS uploads (
  id INTEGER PRIMARY KEY, user_id TEXT NOT NULL,
  conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  original_filename TEXT NOT NULL, uploaded_at TEXT NOT NULL, added_count INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS speakers (
  id INTEGER PRIMARY KEY, user_id TEXT NOT NULL,
  conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  name TEXT NOT NULL, role TEXT NOT NULL, UNIQUE (conversation_id, name));
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY, user_id TEXT NOT NULL,
  conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  seq INTEGER NOT NULL, sent_at TEXT NOT NULL,
  speaker_id INTEGER REFERENCES speakers(id) ON DELETE SET NULL,
  kind TEXT NOT NULL, content TEXT NOT NULL,
  upload_id INTEGER REFERENCES uploads(id) ON DELETE SET NULL,
  UNIQUE (conversation_id, seq));
CREATE TABLE IF NOT EXISTS annotations (
  id INTEGER PRIMARY KEY, user_id TEXT NOT NULL,
  message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  kind TEXT NOT NULL, value TEXT NOT NULL, estimated INTEGER NOT NULL, source TEXT NOT NULL, version INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS enricher_runs (
  user_id TEXT NOT NULL,
  conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  source TEXT NOT NULL, version INTEGER NOT NULL, last_seq INTEGER NOT NULL,
  PRIMARY KEY (conversation_id, source));
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY, user_id TEXT NOT NULL,
  conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  seq_start INTEGER NOT NULL, seq_end INTEGER NOT NULL, summary TEXT NOT NULL, tags TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS qa_logs (
  id INTEGER PRIMARY KEY, user_id TEXT NOT NULL,
  conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  question TEXT NOT NULL, answer_json TEXT NOT NULL, verdict_json TEXT NOT NULL,
  retries INTEGER NOT NULL, tokens TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
  content, content='messages', content_rowid='id', tokenize='trigram');
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
  INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content); END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
  INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.id, old.content); END;
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vec USING vec0(
  chunk_id INTEGER PRIMARY KEY, conversation_id INTEGER PARTITION KEY, embedding float[1024]);
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  DELETE FROM chunk_vec WHERE chunk_id = old.id; END;
