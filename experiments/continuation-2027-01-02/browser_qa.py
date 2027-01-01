"""Offline Chromium smoke check for the local aggregate evidence board."""
from pathlib import Path
import json
import os
from playwright.sync_api import sync_playwright
p=Path(__file__).resolve().parent
result={}
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=os.environ.get("CHROME","/usr/bin/chromium"),headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--single-process","--no-zygote"])
    page=browser.new_page()
    for width,height in [(360,780),(1440,1000)]:
        page.set_viewport_size({"width":width,"height":height})
        errors=[];external=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.on("request",lambda req:external.append(req.url) if req.url.startswith(("https:","http:")) else None)
        page.goto((p/"deepfake_audit.html").as_uri())
        assert page.locator(".result").count()==5
        assert page.get_by_text("48.14%",exact=True).count()==2
        assert page.get_by_text("74.12%",exact=True).count()==2
        assert page.get_by_text("Pending",exact=True).count()==1
        assert page.locator("img").count()==0
        if (p/"dff_private_adaptation.json").exists():
            assert page.get_by_text("Separate held-generator adaptation",exact=False).count()==1
            assert page.get_by_text("Selective coverage",exact=True).count()==3
        overflow=page.evaluate("document.documentElement.scrollWidth > innerWidth")
        assert not overflow and not errors and not external,(overflow,errors,external)
        page.screenshot(path=str(p/f"audit_{width}.png"),full_page=True)
        result[str(width)]={"cards":5,"width_overflow":overflow,"page_errors":errors,"external_requests":external}
    page.close()
    browser.close()
(p/"browser_qa.json").write_text(json.dumps(result,indent=2))
print(result)
