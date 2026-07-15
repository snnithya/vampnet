{
	"patcher" : 	{
		"fileversion" : 1,
		"appversion" : 		{
			"major" : 8,
			"minor" : 6,
			"revision" : 5,
			"architecture" : "x64",
			"modernui" : 1
		}
,
		"classnamespace" : "box",
		"rect" : [ 84.0, 131.0, 1000.0, 780.0 ],
		"bglocked" : 0,
		"openinpresentation" : 0,
		"default_fontsize" : 12.0,
		"default_fontface" : 0,
		"default_fontname" : "Arial",
		"gridonopen" : 1,
		"gridsize" : [ 15.0, 15.0 ],
		"gridsnaponopen" : 1,
		"objectsnaponopen" : 1,
		"statusbarvisible" : 2,
		"toolbarvisible" : 1,
		"lefttoolbarpinned" : 0,
		"toptoolbarpinned" : 0,
		"righttoolbarpinned" : 0,
		"bottomtoolbarpinned" : 0,
		"toolbars_unpinned_last_save" : 0,
		"tallnewobj" : 0,
		"boxanimatetime" : 200,
		"enablehscroll" : 1,
		"enablevscroll" : 1,
		"devicewidth" : 0.0,
		"description" : "",
		"digest" : "",
		"tags" : "",
		"style" : "",
		"subpatcher_template" : "",
		"assistshowspatchername" : 0,
		"boxes" : [ 			{
				"box" : 				{
					"id" : "obj-20",
					"maxclass" : "newobj",
					"numinlets" : 1,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 422.0, 218.0, 72.0, 22.0 ],
					"text" : "expr 1. / $f1"
				}

			}
, 			{
				"box" : 				{
					"floatoutput" : 1,
					"id" : "obj-17",
					"maxclass" : "slider",
					"min" : 1000.0,
					"mult" : 1000.0,
					"numinlets" : 1,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"parameter_enable" : 0,
					"patching_rect" : [ 62.0, 56.0, 20.0, 140.0 ],
					"size" : 9.0
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-13",
					"maxclass" : "message",
					"numinlets" : 2,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 57.0, 251.0, 103.0, 22.0 ],
					"text" : "looplength_ms $1"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-8",
					"maxclass" : "message",
					"numinlets" : 2,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 259.0, 251.0, 31.0, 22.0 ],
					"text" : "play"
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-6",
					"maxclass" : "message",
					"numinlets" : 2,
					"numoutlets" : 1,
					"outlettype" : [ "" ],
					"patching_rect" : [ 194.0, 251.0, 31.0, 22.0 ],
					"text" : "stop"
				}

			}
, 			{
				"box" : 				{
					"bgmode" : 0,
					"border" : 0,
					"clickthrough" : 0,
					"enablehscroll" : 0,
					"enablevscroll" : 0,
					"id" : "obj-3",
					"lockeddragscroll" : 0,
					"lockedsize" : 0,
					"maxclass" : "bpatcher",
					"name" : "unloop-bpatcher.maxpat",
					"numinlets" : 2,
					"numoutlets" : 2,
					"offset" : [ 0.0, 0.0 ],
					"outlettype" : [ "signal", "" ],
					"patching_rect" : [ 552.0, 310.0, 307.0, 469.0 ],
					"viewvisibility" : 1
				}

			}
, 			{
				"box" : 				{
					"bgmode" : 0,
					"border" : 0,
					"clickthrough" : 0,
					"enablehscroll" : 0,
					"enablevscroll" : 0,
					"id" : "obj-2",
					"lockeddragscroll" : 0,
					"lockedsize" : 0,
					"maxclass" : "bpatcher",
					"name" : "unloop-bpatcher.maxpat",
					"numinlets" : 2,
					"numoutlets" : 2,
					"offset" : [ 0.0, 0.0 ],
					"outlettype" : [ "signal", "" ],
					"patching_rect" : [ 155.0, 306.0, 307.0, 469.0 ],
					"viewvisibility" : 1
				}

			}
, 			{
				"box" : 				{
					"id" : "obj-1",
					"maxclass" : "newobj",
					"numinlets" : 2,
					"numoutlets" : 0,
					"patching_rect" : [ 198.0, 854.0, 55.0, 22.0 ],
					"text" : "dac~ 1 2"
				}

			}
 ],
		"lines" : [ 			{
				"patchline" : 				{
					"destination" : [ "obj-2", 0 ],
					"order" : 1,
					"source" : [ "obj-13", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-3", 0 ],
					"order" : 0,
					"source" : [ "obj-13", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-13", 0 ],
					"order" : 1,
					"source" : [ "obj-17", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-20", 0 ],
					"order" : 0,
					"source" : [ "obj-17", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-1", 1 ],
					"order" : 0,
					"source" : [ "obj-2", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-1", 0 ],
					"order" : 1,
					"source" : [ "obj-2", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-1", 1 ],
					"order" : 0,
					"source" : [ "obj-3", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-1", 0 ],
					"order" : 1,
					"source" : [ "obj-3", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-2", 0 ],
					"order" : 1,
					"source" : [ "obj-6", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-3", 0 ],
					"order" : 0,
					"source" : [ "obj-6", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-2", 0 ],
					"order" : 1,
					"source" : [ "obj-8", 0 ]
				}

			}
, 			{
				"patchline" : 				{
					"destination" : [ "obj-3", 0 ],
					"order" : 0,
					"source" : [ "obj-8", 0 ]
				}

			}
 ],
		"parameters" : 		{
			"obj-2::obj-1124" : [ "morph", "dry/wet", 0 ],
			"obj-2::obj-1125" : [ "level[8]", "level", 0 ],
			"obj-2::obj-1128" : [ "gain[4]", "gain", 0 ],
			"obj-2::obj-1140" : [ "overdub", "overdub", 0 ],
			"obj-2::obj-117" : [ "live.drop", "live.drop", 0 ],
			"obj-2::obj-1230" : [ "speed[2]", "speed+", 0 ],
			"obj-2::obj-171" : [ "toggle[2]", "toggle[30]", 0 ],
			"obj-2::obj-295" : [ "button[1]", "button[1]", 0 ],
			"obj-2::obj-316" : [ "toggle[3]", "toggle[3]", 0 ],
			"obj-2::obj-424::obj-12" : [ "number[8]", "number[2]", 0 ],
			"obj-2::obj-424::obj-13" : [ "number[9]", "number[3]", 0 ],
			"obj-2::obj-424::obj-15" : [ "number[2]", "number[2]", 0 ],
			"obj-2::obj-424::obj-19" : [ "number[3]", "number[3]", 0 ],
			"obj-2::obj-424::obj-20" : [ "number", "number", 0 ],
			"obj-2::obj-424::obj-23" : [ "number[4]", "number[3]", 0 ],
			"obj-2::obj-424::obj-26" : [ "number[5]", "number[3]", 0 ],
			"obj-2::obj-424::obj-28" : [ "number[6]", "number[2]", 0 ],
			"obj-2::obj-424::obj-30" : [ "number[7]", "number[2]", 0 ],
			"obj-2::obj-424::obj-347" : [ "periodic", "periodic", 0 ],
			"obj-2::obj-424::obj-349" : [ "drop", "drop", 0 ],
			"obj-2::obj-424::obj-8" : [ "toggle", "toggle", 0 ],
			"obj-2::obj-54" : [ "lpf", "lpf", 0 ],
			"obj-2::obj-55" : [ "tapelength", "length", 0 ],
			"obj-2::obj-76" : [ "hpf", "hpf", 0 ],
			"obj-2::obj-91::obj-156" : [ "live.gain~[26]", "live.gain~", 0 ],
			"obj-2::obj-91::obj-162" : [ "live.gain~[25]", "live.gain~", 0 ],
			"obj-3::obj-1124" : [ "morph[1]", "dry/wet", 0 ],
			"obj-3::obj-1125" : [ "level[1]", "level", 0 ],
			"obj-3::obj-1128" : [ "gain[1]", "gain", 0 ],
			"obj-3::obj-1140" : [ "overdub[1]", "overdub", 0 ],
			"obj-3::obj-117" : [ "live.drop[1]", "live.drop", 0 ],
			"obj-3::obj-1230" : [ "speed[3]", "speed+", 0 ],
			"obj-3::obj-171" : [ "toggle[5]", "toggle[30]", 0 ],
			"obj-3::obj-295" : [ "button[2]", "button[1]", 0 ],
			"obj-3::obj-316" : [ "toggle[4]", "toggle[3]", 0 ],
			"obj-3::obj-424::obj-12" : [ "number[26]", "number[2]", 0 ],
			"obj-3::obj-424::obj-13" : [ "number[24]", "number[3]", 0 ],
			"obj-3::obj-424::obj-15" : [ "number[21]", "number[2]", 0 ],
			"obj-3::obj-424::obj-19" : [ "number[19]", "number[3]", 0 ],
			"obj-3::obj-424::obj-20" : [ "number[25]", "number", 0 ],
			"obj-3::obj-424::obj-23" : [ "number[23]", "number[3]", 0 ],
			"obj-3::obj-424::obj-26" : [ "number[27]", "number[3]", 0 ],
			"obj-3::obj-424::obj-28" : [ "number[22]", "number[2]", 0 ],
			"obj-3::obj-424::obj-30" : [ "number[20]", "number[2]", 0 ],
			"obj-3::obj-424::obj-347" : [ "periodic[1]", "periodic", 0 ],
			"obj-3::obj-424::obj-349" : [ "drop[1]", "drop", 0 ],
			"obj-3::obj-424::obj-8" : [ "toggle[7]", "toggle", 0 ],
			"obj-3::obj-54" : [ "lpf[1]", "lpf", 0 ],
			"obj-3::obj-55" : [ "tapelength[1]", "length", 0 ],
			"obj-3::obj-76" : [ "hpf[1]", "hpf", 0 ],
			"obj-3::obj-91::obj-156" : [ "live.gain~[1]", "live.gain~", 0 ],
			"obj-3::obj-91::obj-162" : [ "live.gain~[2]", "live.gain~", 0 ],
			"parameterbanks" : 			{
				"0" : 				{
					"index" : 0,
					"name" : "",
					"parameters" : [ "-", "-", "-", "-", "-", "-", "-", "-" ]
				}

			}
,
			"parameter_overrides" : 			{
				"obj-3::obj-1124" : 				{
					"parameter_longname" : "morph[1]"
				}
,
				"obj-3::obj-1125" : 				{
					"parameter_longname" : "level[1]"
				}
,
				"obj-3::obj-1128" : 				{
					"parameter_longname" : "gain[1]"
				}
,
				"obj-3::obj-1140" : 				{
					"parameter_longname" : "overdub[1]"
				}
,
				"obj-3::obj-117" : 				{
					"parameter_longname" : "live.drop[1]"
				}
,
				"obj-3::obj-1230" : 				{
					"parameter_longname" : "speed[3]"
				}
,
				"obj-3::obj-424::obj-347" : 				{
					"parameter_longname" : "periodic[1]"
				}
,
				"obj-3::obj-424::obj-349" : 				{
					"parameter_longname" : "drop[1]"
				}
,
				"obj-3::obj-54" : 				{
					"parameter_longname" : "lpf[1]"
				}
,
				"obj-3::obj-55" : 				{
					"parameter_longname" : "tapelength[1]"
				}
,
				"obj-3::obj-76" : 				{
					"parameter_longname" : "hpf[1]"
				}
,
				"obj-3::obj-91::obj-156" : 				{
					"parameter_longname" : "live.gain~[1]"
				}
,
				"obj-3::obj-91::obj-162" : 				{
					"parameter_longname" : "live.gain~[2]"
				}

			}
,
			"inherited_shortname" : 1
		}
,
		"dependency_cache" : [ 			{
				"name" : "dry-wet.maxpat",
				"bootpath" : "~/Projects/vampnet/unloop-hugo/max",
				"patcherrelativepath" : ".",
				"type" : "JSON",
				"implicit" : 1
			}
, 			{
				"name" : "unloop-bpatcher.maxpat",
				"bootpath" : "~/Projects/vampnet/unloop-hugo/max",
				"patcherrelativepath" : ".",
				"type" : "JSON",
				"implicit" : 1
			}
, 			{
				"name" : "vampnet-ui.maxpat",
				"bootpath" : "~/Projects/vampnet/unloop-hugo/max",
				"patcherrelativepath" : ".",
				"type" : "JSON",
				"implicit" : 1
			}
 ],
		"autosave" : 0
	}

}
