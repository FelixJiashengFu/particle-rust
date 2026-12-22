// Print design for both languages. Font lookup is restricted to the bundled
// Typst faces and the fonts shipped with Particle/Dance.
#let fonts = ("HIVE SansText", "HIVE SansCJK", "STIX Two Math", "DejaVu Sans Mono", "霞鶩文楷")
#let mono = ("DejaVu Sans Mono", "HIVE SansCJK", "STIX Two Math", "霞鶩文楷")
#let ink = rgb("#122F43")
#let dim = rgb("#456273")
#let accent = rgb("#006F73")
#let aqua = rgb("#63ECD4")
#let mist = rgb("#EFF6F6")
#let hair = rgb("#C8DBDD")
#let paper = rgb("#FBFCFB")
#let label-text(s, c: dim) = text(s, font: mono, fill: c, size: 8.2pt)
#let bold(body) = text(weight: "bold", stroke: 0.16pt, body)
#let rule(c: hair) = line(length: 100%, stroke: 0.65pt+c)
#let tag = sys.inputs.at("tag")
#set document(title: "Particle/Dance " + tag + " · 完整使用手册 / User Guide", author: "Particle/Dance", date: none)
#set text(font: fonts, fill: ink, lang: "zh", size:10.5pt, ligatures: false, hyphenate: false)
#set par(justify: false, leading: 0.75em, spacing: 1.22em)
#set page(paper:"a4", margin: (left: 19mm, right: 18mm, top: 20.5mm, bottom: 19mm),
    header-ascent: 8mm, footer-descent: 8mm,
    header: context if counter(page).get().first() > 1 {
        set par(leading: 1pt)
        grid(columns:(1fr,auto),align:horizon,
            [#text(9pt, fill: ink, weight: "bold")[Particle/Dance] #h(6pt) #label-text(tag, c: accent)],
            [#link(<contents>)[#text(8.6pt,fill:accent)[回到目录  /  Back to contents]]])
        v(4pt)
        rule()
    },
    footer: context if counter(page).get().first() > 1 {
        set par(leading: 1pt)
        rule()
        v(3pt)
        grid(columns:(1fr,auto),align:horizon,
            [#text(8pt,fill:dim)[#link(<zh>)[中文使用指南]　/　#link(<en>)[English user guide]]],
            label-text(str(counter(page).get().first()) + "   /   " + str(counter(page).final().first())))
    })
#let cover(points) = {
    set page(margin:0pt, fill: ink, header: none, footer: none)
    set text(fill:white)
    set par(leading:0.4em, spacing:0pt)
    place(top+left,dx:19mm,dy:18mm,block(width:172mm)[
        #grid(columns:(1fr,auto),align:horizon,
          [#text(size:10pt,font:mono,tracking:1.1pt,fill:aqua)[SCIENTIFIC STUDIO]],
          [#text(size:12pt,font:mono,fill:aqua)[#tag]])
        #v(4mm)
        #rule(c:rgb("#416577"))
        #v(9mm)
        #text(size:46pt,weight:"bold",tracking:-1pt,stroke:0.55pt+white)[Particle/Dance]
        #v(6mm)
        #text(size:22pt)[分子模拟与材料分析使用手册]
        #v(6mm)
        #text(size:14pt,fill:rgb("#C2DAE7"))[Molecular simulation and materials analysis]
        #v(2.5mm)
        #text(size:14pt,fill:rgb("#C2DAE7"))[User guide]
    ])
    place(top+left,dx:19mm,dy:98mm,points)
    place(top+left,dx:19mm,dy:240mm,block(width:172mm)[
        #text(size:9pt,fill:rgb("#BCD3DE"))[耦合转子的二维平衡分布　/　Coupled rotors · 36,000 equilibrium samples]
        #v(5mm)
        #rule(c:rgb("#416577"))
        #v(6mm)
        #grid(columns:(1fr,1fr),gutter:7mm,
            link(<zh>)[#text(size:16pt,fill:aqua)[中文使用指南　→]],
            align(right,link(<en>)[#text(size:16pt,fill:aqua)[English guide  →]]))
    ])
    // Keep an in-flow item on the cover even though the art is placed.
    box(width:0pt,height:1pt)
    pagebreak()
}
#let toc-entry(n, z, e) = context {
    let a=label("zh-"+str(n))
    let b=label("en-"+str(n))
    let pn(l)=label-text(str(counter(page).at(l).first()), c: accent)
    block(width:100%, below:0pt,above:0pt,stroke:(bottom:0.35pt+hair),inset:(y:8.5pt), breakable:false)[
      #grid(columns:(8%,33%,7%,45%,7%),align:(left+horizon,left+horizon,right+horizon,left+horizon,right+horizon),
        label-text(if n < 10 {"0"+str(n)}else{str(n)}, c: accent),link(a,z),link(a,pn(a)),pad(left:11pt,link(b,e)),link(b,pn(b)))
    ]
}
#let cmd(s)=text(font:mono,size:0.88em,fill:rgb("#135565"),s)
#let contents(entries) = {
    [#heading(level:1)[目录 / Contents] <contents>]
    v(5pt)
    text(10pt,fill:dim)[点击章节名跳至相应语言。每章标题旁可切换语言。\
       Select a chapter in either language. The chapter headings link to the other edition.]
    v(12pt)
    block(width:100%, fill:ink,inset:7pt,below:0pt)[
      #grid(columns:(48%,52%),text(9.5pt,fill:white)[中文使用指南],text(9.5pt,fill:white)[English user guide])
    ]
    set text(size:10.1pt)
    for (i,entry) in entries.enumerate() {toc-entry(i+1,entry.at(0),entry.at(1))}
    v(13pt)
    block(width:100%,fill:mist,inset:10pt,breakable:false)[
       #text(9.5pt,fill:ink)[原生程序可离线打开示例。高级科研工具需要单独配置 Python 环境。\
       Native examples run offline. External research tools require a separate Python environment.]
    ]
    v(12pt)
    text(10pt,fill:accent,weight:"bold")[工作区快捷键  /  Workspace shortcuts]
    v(7pt)
    grid(columns:(41%,31%,28%),row-gutter:7pt,
      text(9pt,fill:dim)[工作区 / Workspace],text(9pt,fill:dim)[Windows · Linux],text(9pt,fill:dim)[macOS],
      [能源实验室 · Energy Lab],cmd("Ctrl+Shift+E"),cmd("⇧⌘E"),
      [环己烷 · DeePMD],cmd("Ctrl+Shift+D"),cmd("⇧⌘D"),
      [自由能 · Free Energy],cmd("Ctrl+Shift+U"),cmd("⇧⌘U"),
      [分子工作台 · ZAO],cmd("Ctrl+Shift+Z"),cmd("⇧⌘Z"),
      [材料实验室 · Materials Lab],cmd("Ctrl+L"),cmd("⌘L"))
}
#let start-part(lang,body)={
    pagebreak(weak:true)
    if lang=="zh" {[#heading(level:1,body) <zh>]} else {[#heading(level:1,body) <en>]}
}
#let chapter(n,lang,body)={
    let other=if lang=="zh" {"en"}else{"zh"}
    let swap=if lang=="zh" {"English  →"}else{"中文  →"}
    block(width:100%,above:16pt,below:6pt,sticky:true)[
        #rule(c:accent)
        #v(3pt)
        #grid(columns:(26pt,1fr,64pt),align:(left+horizon,left+horizon,right+horizon),
          text(fill:accent,font:mono,size:12pt,weight:"bold",if n < 10 {"0"+str(n)}else{str(n)}),
          body,
          link(label(other+"-"+str(n)),text(fill:accent,size:9pt,swap)))
    ]
}
#let ext(url,body)=link(url,text(fill:accent,body))
#let code(s, sz) = {
    set par(leading:0.41em,spacing:0pt)
    block(width:100%,fill:mist,stroke:(left:2pt+accent),inset:(x:9pt,y:7pt),
       breakable: s.split("\n").len() > 14, above:6pt,below:8pt)[
        #set text(font:mono,size:sz*1pt,fill:ink)
        #show raw: set text(font:mono,size:sz*1pt,fill:ink)
        #raw(s,block:true,lang:none)
    ]
}
#let picture(src,cap,w)={
    block(width:100%,breakable:false,above:8pt,below:9pt)[
        #align(center,image(src,width:w*1%,alt:cap))
        #v(2pt)
        #text(size:8.8pt,fill:dim,cap)
    ]
}
#let tab(widths,cells)={
    set text(size:9.5pt)
    set par(leading:0.57em,spacing:6pt)
    let n=widths.len()
    table(columns:widths, align:left+horizon, inset:(x:6pt,y:5.2pt),
        stroke:(x: none, y: 0.4pt + hair),
        fill:(x,y)=> if y==0 {ink}else if calc.odd(y) {rgb("#F2F7F7")}else{white},
        table.header(repeat:true,..cells.slice(0,n).map(it=>text(weight:"bold",fill:white,it))),
        ..cells.slice(n).map(it=>table.cell(breakable:false,it)))
}
#show heading.where(level:1): it => block(above:0pt,below:12pt,sticky:true)[#text(22pt,fill:ink,weight:"bold",stroke:0.22pt+ink,it.body)]
#show heading.where(level:2): it => block(above:0pt,below:0pt,sticky:true)[#text(15.5pt,fill:ink,weight:"bold",stroke:0.15pt+ink,it.body)]
#show heading.where(level:3): it => block(above:14pt,below:8pt,sticky:true)[#text(12.6pt,weight:"bold",fill:accent,stroke:0.09pt+accent,it.body)]
#show heading.where(level:4): it => block(above:10pt,below:6pt,sticky:true)[#text(10.7pt,weight:"bold",fill:ink,it.body)]
#show strong: it=>bold(it.body)
#set list(marker:text(fill:accent)[•],indent:2pt,body-indent:6pt,spacing:10pt)
#set enum(numbering:n=>text(fill:accent,weight:"bold",str(n)+"."),indent:0pt,body-indent:6pt,spacing:11pt)
