"""Resumable ranged downloader for the two pinned 1024 TRELLIS.2 checkpoints."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import threading

HERE=Path(__file__).resolve().parent
REV='af44b45f2e35a493886929c6d786e563ec68364d'
FILES={
    'shape': ('slat_flow_img2shape_dit_1_3B_1024_bf16', 2584574424,'07cd0596f634c5adc1890023d16023afc5eed02fb84b22bb23aff5bf0030fbbd'),
    'texture': ('slat_flow_imgshape2tex_dit_1_3B_1024_bf16', 2584672728,'580401269059a339b8318ab9ced459a13ba63391721c83a6c383198c29e77686'),
}


def digest(path):
    with open(path,'rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def download(stage, workers, part_bytes):
    stem,size,expected=FILES[stage]
    url=f'https://huggingface.co/microsoft/TRELLIS.2-4B/resolve/{REV}/ckpts/{stem}'
    output=HERE/'weights'/'ckpts'/(stem+'.safetensors')
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        if output.stat().st_size==size and digest(output)==expected:
            print(f'{stage}: verified existing checkpoint',flush=True); return
        raise RuntimeError(f'{output} exists but does not match the official SHA-256')
    cfg=output.with_suffix('.json')
    if not cfg.exists():
        target=cfg.with_suffix('.json.part')
        subprocess.run(['curl.exe','--silent','--show-error','--fail','--location','--retry','3','--connect-timeout','20','--max-time','120','--output',str(target),url+'.json'],check=True)
        os.replace(target,cfg)
    pieces=HERE/'download_parts'/stage
    pieces.mkdir(parents=True,exist_ok=True)
    n=math.ceil(size/part_bytes)
    def expected_len(index): return min(part_bytes,size-index*part_bytes)
    def piece(index): return pieces/f'{index:04d}.part'
    stop = threading.Event()
    def fetch(index):
        part=piece(index); length=expected_len(index)
        if part.exists() and part.stat().st_size==length:
            return length
        tmp=part.with_suffix('.partial')
        segment=part.with_suffix('.resume')
        start=index*part_bytes; end=start+length-1
        no_progress=0
        while not stop.is_set():
            saved=tmp.stat().st_size if tmp.exists() else 0
            if saved>length:
                raise RuntimeError(f'{stage}: part {index} has invalid partial size {saved}')
            if saved==length:
                os.replace(tmp,part); return length
            # Retain received bytes even if the connection resets mid-range.
            remaining=length-saved
            result=subprocess.run(['curl.exe','--silent','--show-error','--fail','--location','--connect-timeout','20','--max-time','420','--max-filesize',str(remaining),'--range',f'{start+saved}-{end}','--output',str(segment),'--write-out','%{http_code} %{size_download}',url+'.safetensors'],capture_output=True,text=True)
            response=result.stdout.strip().split()
            received=segment.stat().st_size if segment.exists() and len(response)==2 and response[0]=='206' else 0
            if received and received <= remaining and str(received)==response[1]:
                with open(tmp,'ab') as dest,open(segment,'rb') as src:
                    shutil.copyfileobj(src,dest,4*1024*1024)
                segment.unlink(missing_ok=True)
                no_progress=0
                if saved+received==length:
                    os.replace(tmp,part);return length
                print(f'{stage}: preserved partial {index}: {saved+received:,}/{length:,} bytes',flush=True)
            else:
                # A DNS failure does not erase part bytes already present on disk.
                no_progress+=1
                print(f'{stage}: part {index} no progress {no_progress}: {result.returncode} {result.stdout.strip()} {result.stderr.strip()[-175:]}',flush=True)
                if no_progress>=6:
                    stop.set()
                    raise RuntimeError(f'{stage}: repeated network failures; partial bytes were retained')
                time.sleep(min(8*no_progress,45))
        raise RuntimeError('Download paused because another range encountered repeated failures')
    completed=sum(expected_len(i) for i in range(n) if piece(i).exists() and piece(i).stat().st_size==expected_len(i))
    pending=[i for i in range(n) if not piece(i).exists() or piece(i).stat().st_size!=expected_len(i)]
    initial=completed;t0=time.monotonic()
    print(f'{stage}: {completed:,}/{size:,} bytes complete ({n-len(pending)}/{n} parts); {workers} simultaneous ranges',flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(fetch,i):i for i in pending}
        try:
            for future in as_completed(futures):
                completed+=future.result(); elapsed=max(time.monotonic()-t0,.01)
                speed=(completed-initial)/elapsed
                print(f'{stage}: {100*completed/size:6.2f}% | {completed/1e9:.3f}/{size/1e9:.3f} GB | {speed/1e6:.2f} MB/s | ETA {(size-completed)/max(speed,1)/60:.1f} min',flush=True)
        except BaseException:
            stop.set()
            for f in futures:f.cancel()
            raise
    temp=output.with_suffix('.safetensors.assembling')
    hasher=hashlib.sha256()
    with open(temp,'wb') as dest:
        for i in range(n):
            part=piece(i)
            with open(part,'rb') as src:
                while block:=src.read(4*1024*1024):
                    dest.write(block);hasher.update(block)
    actual=hasher.hexdigest()
    if temp.stat().st_size!=size or actual!=expected:
        raise RuntimeError(f'Checkpoint SHA-256 mismatch: {actual} expected {expected}')
    os.replace(temp,output)
    print(f'{stage}: verified SHA-256 {actual}; {output}',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=FILES)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--part_mib',type=int,default=32)
    a=parser.parse_args()
    download(a.stage,a.workers,a.part_mib*1024*1024)

if __name__=='__main__':main()
