import os
import json
import pathlib
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from vinano.teacher import collect

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        p=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path!="/v1/chat/completions" or self.headers["Authorization"]!="Bearer test-only":
            self.send_error(401); return
        self.server.calls+=1
        body=json.dumps({"model":"mock","choices":[{"message":{"content":"Câu trả lời: "+p["messages"][0]["content"]},"finish_reason":"stop"}]},ensure_ascii=False).encode("utf-8")
        self.send_response(200); self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self,*args):
        pass

class TeacherTests(unittest.TestCase):
    def test_collection_budget_and_resume(self):
        srv=ThreadingHTTPServer(("127.0.0.1",0),Handler); srv.calls=0
        t=threading.Thread(target=srv.serve_forever,daemon=True); t.start()
        try:
            with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{"VINANO_API_KEY":"test-only"}):
                prompts=pathlib.Path(d)/"prompts.jsonl"; out=pathlib.Path(d)/"answers.jsonl"
                prompts.write_text('{"prompt":"Một"}\n{"prompt":"Hai"}\n',encoding="utf-8")
                cfg={"base_url":f"http://127.0.0.1:{srv.server_port}/v1","model":"mock","distillation_authorized":True,"max_calls":1}
                self.assertEqual(collect(cfg,prompts,out),1)
                self.assertEqual(collect(cfg,prompts,out),1)
                self.assertEqual(collect(cfg,prompts,out),0)
                rows=[json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(srv.calls,2)
                self.assertEqual([r["answer"] for r in rows],["Câu trả lời: Một","Câu trả lời: Hai"])
                self.assertNotIn("test-only",out.read_text(encoding="utf-8"))
        finally:
            srv.shutdown(); srv.server_close(); t.join()
