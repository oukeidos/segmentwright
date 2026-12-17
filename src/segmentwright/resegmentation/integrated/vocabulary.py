"""Fixed order of sparse boundary features in the point classifier."""

COL = """
gram.L… gram.L。 gram.Lあ gram.Lあっ gram.Lい gram.Lいい
gram.Lいで gram.Lいま gram.Lいや gram.Lう gram.Lうん gram.Lえ
gram.Lえっ gram.Lお gram.Lか gram.Lかっ gram.Lから gram.Lか？
gram.Lが gram.Lき gram.Lく gram.Lけ gram.Lけど gram.Lこ
gram.Lこと gram.Lこれ gram.Lご gram.Lさ gram.Lさん gram.Lし
gram.Lした gram.Lして gram.Lじ gram.Lじゃ gram.Lす gram.Lすか
gram.Lせ gram.Lそ gram.Lそう gram.Lそれ gram.Lた gram.Lたら
gram.Lたん gram.Lだ gram.Lだけ gram.Lだっ gram.Lち gram.Lちゃ
gram.Lちょ gram.Lっ gram.Lった gram.Lって gram.Lっと gram.Lつ
gram.Lて gram.Lてい gram.Lてく gram.Lてる gram.Lで gram.Lです
gram.Lでも gram.Lと gram.Lど gram.Lどう gram.Lな gram.Lない
gram.Lなん gram.Lに gram.Lね gram.Lの gram.Lは gram.Lはい
gram.Lま gram.Lまし gram.Lます gram.Lみ gram.Lめ gram.Lも
gram.Lもう gram.Lゃ gram.Lゃん gram.Lや gram.Lょ gram.Lよ
gram.Lら gram.Lり gram.Lる gram.Lれ gram.Lろ gram.Lわ gram.Lを
gram.Lん gram.Lんだ gram.Lんで gram.Lんな gram.Lイ gram.Lス
gram.Lッ gram.Lフ gram.Lン gram.Lー gram.L一 gram.L人 gram.L今
gram.L何 gram.L大 gram.L思 gram.L日 gram.L生 gram.L私 gram.L見
gram.L言 gram.L！ gram.L？ gram.L～ gram.L｡ gram.R… gram.R。
gram.Rあ gram.Rあっ gram.Rい gram.Rいい gram.Rいで gram.Rいま
gram.Rいや gram.Rう gram.Rうん gram.Rえ gram.Rえっ gram.Rお
gram.Rか gram.Rかっ gram.Rから gram.Rか？ gram.Rが gram.Rき
gram.Rく gram.Rけ gram.Rけど gram.Rこ gram.Rこと gram.Rこれ
gram.Rご gram.Rさ gram.Rさん gram.Rし gram.Rした gram.Rして
gram.Rじ gram.Rじゃ gram.Rす gram.Rすか gram.Rせ gram.Rそ
gram.Rそう gram.Rそれ gram.Rた gram.Rたの gram.Rたら gram.Rたん
gram.Rだ gram.Rだけ gram.Rだっ gram.Rち gram.Rちゃ gram.Rちょ
gram.Rっ gram.Rった gram.Rって gram.Rっと gram.Rつ gram.Rて
gram.Rてい gram.Rてく gram.Rてる gram.Rで gram.Rです gram.Rでも
gram.Rと gram.Rど gram.Rどう gram.Rな gram.Rない gram.Rなん
gram.Rに gram.Rね gram.Rの gram.Rは gram.Rはい gram.Rま
gram.Rまし gram.Rます gram.Rみ gram.Rめ gram.Rも gram.Rもう
gram.Rゃ gram.Rゃな gram.Rゃん gram.Rや gram.Rょ gram.Rよ
gram.Rら gram.Rり gram.Rる gram.Rれ gram.Rろ gram.Rわ gram.Rを
gram.Rん gram.Rんだ gram.Rんで gram.Rんな gram.Rイ gram.Rス
gram.Rッ gram.Rフ gram.Rン gram.Rー gram.R一 gram.R人 gram.R今
gram.R何 gram.R大 gram.R思 gram.R日 gram.R生 gram.R私 gram.R見
gram.R言 gram.R！ gram.R？ gram.R～ gram.R｡ llm.medium
morph.L代名詞 morph.L副詞 morph.L助動詞 morph.L助詞 morph.L動詞
morph.L名詞 morph.L形容詞 morph.L形状詞 morph.L感動詞 morph.L接尾辞
morph.L接続詞 morph.L接頭辞 morph.L補助記号 morph.L記号 morph.L連体詞
morph.R代名詞 morph.R副詞 morph.R助動詞 morph.R助詞 morph.R動詞
morph.R名詞 morph.R形容詞 morph.R形状詞 morph.R感動詞 morph.R接尾辞
morph.R接続詞 morph.R接頭辞 morph.R補助記号 morph.R記号 morph.R連体詞
morph.block morph.conj morph.connect morph.edge
morph.final morph.pair代名詞代名詞 morph.pair代名詞副詞
morph.pair代名詞助動詞 morph.pair代名詞助詞 morph.pair代名詞動詞
morph.pair代名詞名詞 morph.pair代名詞形容詞 morph.pair代名詞形状詞
morph.pair代名詞感動詞 morph.pair代名詞接尾辞 morph.pair代名詞接頭辞
morph.pair代名詞補助記号 morph.pair代名詞記号 morph.pair代名詞連体詞
morph.pair副詞代名詞 morph.pair副詞副詞 morph.pair副詞助動詞
morph.pair副詞助詞 morph.pair副詞動詞 morph.pair副詞名詞
morph.pair副詞形容詞 morph.pair副詞形状詞 morph.pair副詞感動詞
morph.pair副詞接尾辞 morph.pair副詞接続詞 morph.pair副詞接頭辞
morph.pair副詞補助記号 morph.pair副詞記号 morph.pair副詞連体詞
morph.pair助動詞代名詞 morph.pair助動詞副詞 morph.pair助動詞助動詞
morph.pair助動詞助詞 morph.pair助動詞動詞 morph.pair助動詞名詞
morph.pair助動詞形容詞 morph.pair助動詞形状詞 morph.pair助動詞感動詞
morph.pair助動詞接尾辞 morph.pair助動詞接続詞 morph.pair助動詞接頭辞
morph.pair助動詞補助記号 morph.pair助動詞記号 morph.pair助動詞連体詞
morph.pair助詞代名詞 morph.pair助詞副詞 morph.pair助詞助動詞
morph.pair助詞助詞 morph.pair助詞動詞 morph.pair助詞名詞
morph.pair助詞形容詞 morph.pair助詞形状詞 morph.pair助詞感動詞
morph.pair助詞接尾辞 morph.pair助詞接続詞 morph.pair助詞接頭辞
morph.pair助詞補助記号 morph.pair助詞記号 morph.pair助詞連体詞
morph.pair動詞代名詞 morph.pair動詞副詞 morph.pair動詞助動詞
morph.pair動詞助詞 morph.pair動詞動詞 morph.pair動詞名詞
morph.pair動詞形容詞 morph.pair動詞形状詞 morph.pair動詞感動詞
morph.pair動詞接尾辞 morph.pair動詞接続詞 morph.pair動詞接頭辞
morph.pair動詞補助記号 morph.pair動詞記号 morph.pair動詞連体詞
morph.pair名詞代名詞 morph.pair名詞副詞 morph.pair名詞助動詞
morph.pair名詞助詞 morph.pair名詞動詞 morph.pair名詞名詞
morph.pair名詞形容詞 morph.pair名詞形状詞 morph.pair名詞感動詞
morph.pair名詞接尾辞 morph.pair名詞接続詞 morph.pair名詞接頭辞
morph.pair名詞補助記号 morph.pair名詞記号 morph.pair名詞連体詞
morph.pair形容詞代名詞 morph.pair形容詞副詞 morph.pair形容詞助動詞
morph.pair形容詞助詞 morph.pair形容詞動詞 morph.pair形容詞名詞
morph.pair形容詞形容詞 morph.pair形容詞形状詞 morph.pair形容詞感動詞
morph.pair形容詞接尾辞 morph.pair形容詞接頭辞 morph.pair形容詞補助記号
morph.pair形容詞記号 morph.pair形容詞連体詞 morph.pair形状詞代名詞
morph.pair形状詞副詞 morph.pair形状詞助動詞 morph.pair形状詞助詞
morph.pair形状詞動詞 morph.pair形状詞名詞 morph.pair形状詞形容詞
morph.pair形状詞形状詞 morph.pair形状詞感動詞 morph.pair形状詞接尾辞
morph.pair形状詞補助記号 morph.pair形状詞記号 morph.pair形状詞連体詞
morph.pair感動詞代名詞 morph.pair感動詞副詞 morph.pair感動詞助動詞
morph.pair感動詞助詞 morph.pair感動詞動詞 morph.pair感動詞名詞
morph.pair感動詞形容詞 morph.pair感動詞形状詞 morph.pair感動詞感動詞
morph.pair感動詞接尾辞 morph.pair感動詞接続詞 morph.pair感動詞接頭辞
morph.pair感動詞補助記号 morph.pair感動詞記号 morph.pair感動詞連体詞
morph.pair接尾辞代名詞 morph.pair接尾辞副詞 morph.pair接尾辞助動詞
morph.pair接尾辞助詞 morph.pair接尾辞動詞 morph.pair接尾辞名詞
morph.pair接尾辞形容詞 morph.pair接尾辞形状詞 morph.pair接尾辞感動詞
morph.pair接尾辞接尾辞 morph.pair接尾辞接続詞 morph.pair接尾辞接頭辞
morph.pair接尾辞補助記号 morph.pair接尾辞記号 morph.pair接尾辞連体詞
morph.pair接続詞代名詞 morph.pair接続詞副詞 morph.pair接続詞助詞
morph.pair接続詞動詞 morph.pair接続詞名詞 morph.pair接続詞形容詞
morph.pair接続詞形状詞 morph.pair接続詞感動詞 morph.pair接続詞接続詞
morph.pair接続詞接頭辞 morph.pair接続詞補助記号 morph.pair接続詞記号
morph.pair接続詞連体詞 morph.pair接頭辞副詞 morph.pair接頭辞助詞
morph.pair接頭辞動詞 morph.pair接頭辞名詞 morph.pair接頭辞形容詞
morph.pair接頭辞形状詞 morph.pair接頭辞接頭辞 morph.pair接頭辞補助記号
morph.pair接頭辞記号 morph.pair補助記号代名詞 morph.pair補助記号副詞
morph.pair補助記号助動詞 morph.pair補助記号助詞 morph.pair補助記号動詞
morph.pair補助記号名詞 morph.pair補助記号形容詞 morph.pair補助記号形状詞
morph.pair補助記号感動詞 morph.pair補助記号接尾辞 morph.pair補助記号接続詞
morph.pair補助記号接頭辞 morph.pair補助記号補助記号 morph.pair補助記号記号
morph.pair補助記号連体詞 morph.pair記号代名詞 morph.pair記号副詞
morph.pair記号助動詞 morph.pair記号助詞 morph.pair記号動詞
morph.pair記号名詞 morph.pair記号形容詞 morph.pair記号形状詞
morph.pair記号感動詞 morph.pair記号接尾辞 morph.pair記号接続詞
morph.pair記号接頭辞 morph.pair記号補助記号 morph.pair記号記号
morph.pair記号連体詞 morph.pair連体詞代名詞 morph.pair連体詞副詞
morph.pair連体詞助詞 morph.pair連体詞動詞 morph.pair連体詞名詞
morph.pair連体詞形容詞 morph.pair連体詞形状詞 morph.pair連体詞感動詞
morph.pair連体詞接尾辞 morph.pair連体詞接続詞 morph.pair連体詞接頭辞
morph.pair連体詞補助記号 morph.pair連体詞連体詞 syn.LROOT syn.Lacl
syn.Ladvcl syn.Ladvmod syn.Lamod syn.Laux syn.Lcase
syn.Lcc syn.Lccomp syn.Lcompound syn.Lcop syn.Lcsubj
syn.Ldep syn.Ldet syn.Ldiscourse syn.Ldislocated
syn.Lfixed syn.Lmark syn.Lnmod syn.Lnsubj syn.Lnummod
syn.Lobj syn.Lobl syn.Lpunct syn.RROOT syn.Racl
syn.Radvcl syn.Radvmod syn.Ramod syn.Raux syn.Rcase
syn.Rcc syn.Rccomp syn.Rcompound syn.Rcop syn.Rcsubj
syn.Rdep syn.Rdet syn.Rdiscourse syn.Rdislocated
syn.Rfixed syn.Rmark syn.Rnmod syn.Rnsubj syn.Rnummod
syn.Robj syn.Robl syn.Rpunct syn.bun syn.clause
syn.cross syn.edge syn.linked syn.name syn.root syn.sent
time.dl time.dr time.edge time.gap time.long time.post
time.pre time.short time.weak txt.bad txt.digit txt.end
txt.honor txt.micro txt.repeat txt.reply txt.soft
txt.stop vad.pause vad.quiet vad.ratio voice.12.clear
voice.12.conf voice.12.diff voice.12.dual voice.12.entry
voice.12.margin voice.12.other voice.12.same
voice.12.shift voice.32.clear voice.32.conf
voice.32.diff voice.32.dual voice.32.entry
voice.32.margin voice.32.other voice.32.same
voice.32.shift voice.64.clear voice.64.conf
voice.64.diff voice.64.dual voice.64.entry
voice.64.margin voice.64.other voice.64.same
voice.64.shift
""".split()
