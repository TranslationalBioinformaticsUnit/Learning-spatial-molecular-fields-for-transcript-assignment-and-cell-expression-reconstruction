"""Verified source-to-physical conversion; model architecture is unaffected."""
import polars as pl

def physical_xy(cfg,x='source_x',y='source_y'):
 transform=cfg.get('xy_source_transform')
 if transform:
  if transform['type']!='inverse_scs_rounded_native':raise ValueError('Unknown coordinate transform')
  return [((pl.col(col).cast(pl.Float64)-transform[axis]['B'])/transform[axis]['A']).round(0).alias(axis+'_um') for col,axis in [(x,'x'),(y,'y')]]
 scale=cfg['xy_um_per_source_unit']
 if scale is None:raise ValueError('Physical coordinates unresolved')
 return [(pl.col(x).cast(pl.Float64)*scale).alias('x_um'),(pl.col(y).cast(pl.Float64)*scale).alias('y_um')]
