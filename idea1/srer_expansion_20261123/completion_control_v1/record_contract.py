"""Pure checks for matched decoding results; no gold or efficacy access."""
def validate_record(row, expected, arm, export_hash, protocol_hash):
 def require(ok,msg):
  if not ok:raise ValueError(msg)
 for key in ['id','group_id','sheet_sha256']:require(row.get(key)==expected[key],'Input identity mismatch: '+key)
 require(row.get('arm')==arm,'Arm mismatch')
 require(row.get('export_sha256')==export_hash,'Adapter identity mismatch')
 require(row.get('protocol_sha256')==protocol_hash,'Protocol identity mismatch')
 a,b=row['generation256'],row['generation1024']
 for g in [a,b]:
  require(isinstance(g.get('token_ids'),list) and all(type(x) is int and x>=0 for x in g['token_ids']),'Invalid generated token IDs')
  require(g.get('gen_len')==len(g['token_ids']),'Token count mismatch')
  require(g['gen_len']<=g['max_new_tokens'],'Generation over cap')
  require(g.get('num_visual_tokens')==512,'Visual token budget mismatch')
  require(g.get('cap_hit')==(g['gen_len']>=g['max_new_tokens'] and not g['eos']),'Cap classification mismatch')
 require(a['max_new_tokens']==256,'Wrong short policy')
 require(b['token_ids'][:len(a['token_ids'])]==a['token_ids'],'Prefix drift')
 require(b['prompt_sha256']==a['prompt_sha256'],'Prompt drift')
 require(row['long_rerun']==a['cap_hit'],'Conditional rerun policy drift')
 if a['cap_hit']:require(b['max_new_tokens']==1024,'Wrong long policy')
 else:require(a==b,'Non-cap output changed')
 return True
