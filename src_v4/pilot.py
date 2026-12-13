import torch
def masks(model,mask):
    attention,local=model._update_attention_mask(mask,output_attentions=False)
    pos=torch.arange(mask.shape[1],device=mask.device).unsqueeze(0)
    return dict(attention_mask=attention,sliding_window_mask=local,position_ids=pos)
