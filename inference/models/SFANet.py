import numpy as np 
from tensorflow.keras import Model, layers, initializers, losses, regularizers
from tensorflow.keras.layers import concatenate
from .VGG import VGG, BaseConv
from tensorflow.keras import backend as K
from tensorflow.keras.activations import relu
import tensorflow as tf
import json

# Reference for implementing multi-outputs on custom loss fuction
# https://github.com/keras-team/keras/issues/13453

class BackEnd(Model):
    def __init__(self,half_res=False):
        super(BackEnd,self).__init__()
        self.half_res = half_res

        self.upsample = layers.UpSampling2D(2,interpolation='bilinear')
        self.conv1 = BaseConv(256, 1, 1, activation='relu', use_bn=True)
        self.conv2 = BaseConv(256, 3, 1, activation='relu', use_bn=True)

        self.conv3 = BaseConv(128, 1, 1, activation='relu', use_bn=True)
        self.conv4 = BaseConv(128, 3, 1, activation='relu', use_bn=True)

        self.conv5 = BaseConv(64, 1, 1, activation='relu', use_bn=True)
        self.conv6 = BaseConv(64, 3, 1, activation='relu', use_bn=True)
        self.conv7 = BaseConv(32, 3, 1, activation='relu', use_bn=True)

        if not self.half_res:
            self.conv8 = BaseConv(32, 1, 1, activation='relu', use_bn=True)
            self.conv9 = BaseConv(32, 3, 1, activation='relu', use_bn=True)
            self.conv10 = BaseConv(32, 3, 1, activation='relu', use_bn=True)
    
    def call(self,inputs):
        if self.half_res:
            conv2_2, conv3_3, conv4_3, conv5_3 = inputs
        else:
            conv1_2, conv2_2, conv3_3, conv4_3, conv5_3 = inputs

        x = self.upsample(conv5_3)

        x = tf.concat([x, conv4_3], axis=-1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.upsample(x)

        x = tf.concat([x, conv3_3], axis=-1)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.upsample(x)

        x = tf.concat([x, conv2_2], axis=-1)
        x = self.conv5(x)
        x = self.conv6(x)
        x = self.conv7(x)
        
        if not self.half_res:
            x = self.upsample(x)
            x = tf.concat([x, conv1_2], axis=-1)
            x = self.conv8(x)
            x = self.conv9(x)
            x = self.conv10(x)

        return x

class SFANet(Model):
    
    def __init__(self, half_res=True, film_hidden=64, film_dropout=0.1, scale_min=0.1):
        super(SFANet, self).__init__()
        output_layers = [3,6,9,12] if half_res else [1,3,6,9,12]
        self.vgg = VGG(output_layers=output_layers)
        
        self.amp = BackEnd(half_res=half_res)
        self.dmp = BackEnd(half_res=half_res)
        self.scale = BackEnd(half_res=half_res)
        
        self.conv_att   = BaseConv(1, 1, 1, activation='sigmoid', use_bn=True)
        self.conv_out   = BaseConv(1, 1, 1, activation=None,      use_bn=False)
        self.conv_scale = BaseConv(1, 1, 1, 
                           # activation=None,
                           # activation=lambda x: relu(x, threshold=0.1),
                           activation=lambda x: tf.nn.softplus(x) + scale_min,
                           use_bn=False)

        # ---- MLP for FiLM on branch features (C=32 from BackEnd) ----
        self.film_hidden = film_hidden
        self.film_dropout = film_dropout
        self.geo_dense1  = layers.Dense(film_hidden, activation='relu',
                                        kernel_regularizer=regularizers.l2(1e-4), name='geo_dense1')
        self.geo_drop    = layers.Dropout(film_dropout, name='geo_drop')
        self.film_gamma  = layers.Dense(32, activation='tanh', name='film_gamma')  # scale per channel
        self.film_beta   = layers.Dense(32, activation='tanh', name='film_beta')   # bias per channel

    def _apply_film(self, feat, geo):
        """feat: (B,H,W,32), geo: (B,D) -> FiLM(feat)"""
        if geo is None:
            return feat
        h = self.geo_dense1(geo)
        if self.film_dropout and self.film_dropout > 0:
            h = self.geo_drop(h)
        gamma = self.film_gamma(h)   # (B,32)
        beta  = self.film_beta(h)    # (B,32)
        gamma = tf.reshape(gamma, (-1, 1, 1, 32))
        beta  = tf.reshape(beta,  (-1, 1, 1, 32))
        return (1.0 + gamma) * feat + beta
    
    
    def call(self, inputs):
        """
        inputs: image  OR  [image, geo]
        returns: dmp, amp, scale (final heads)
        """
        if isinstance(inputs, (list, tuple)) and len(inputs) == 2:
            x, geo = inputs
        else:
            x, geo = inputs, None

        x = self.vgg(x)                    # VGG feature pyramid
        amp_feat   = self.amp(x)           # (B,H,W,32)
        dmp_feat   = self.dmp(x)           # (B,H,W,32)
        scale_feat = self.scale(x)         # (B,H,W,32)

        # ---- NEW: FiLM each branch’s feature with geo ----
        amp_feat   = self._apply_film(amp_feat, geo)
        dmp_feat   = self._apply_film(dmp_feat, geo)
        scale_feat = self._apply_film(scale_feat, geo)

        # Heads (unchanged topology)
        amp_out = self.conv_att(amp_feat)              # (B,H,W,1), sigmoid
        dmp_out = self.conv_out(amp_out * dmp_feat)    # gated then 1x1
        
        # Predict scale map (SAHR)
        scale_out = self.conv_scale(scale_feat)        # softplus + 0.1 

        return dmp_out, amp_out, scale_out

    
def build_model(input_shape, preprocess_fn=None, bce_loss_weight=0.1,
                half_res=False, backbone=None, encoder_weights=None,
                geo_mode='none', geo_dim=None, film_hidden=64, film_dropout=0.1, scale_min=0.1):
    """
    If geo_mode != 'none', expects a second input 'geo' with shape (geo_dim,)
    and returns models whose input list is [image, geo]; otherwise only [image].
    """
    # image input + preprocess
    image = layers.Input(input_shape, name='image')
    image_preprocessed = layers.Lambda(lambda x: preprocess_fn(x), name='preprocess')(image)

    # optional geo input
    inputs = [image]
    sfanet = SFANet(half_res=half_res, film_hidden=film_hidden, film_dropout=film_dropout, scale_min=scale_min)

    if geo_mode and geo_mode != 'none' and geo_dim is not None:
        geo_in = layers.Input(shape=(geo_dim,), name='geo')
        dmp, amp, scale = sfanet([image_preprocessed, geo_in])
        inputs.append(geo_in)
    else:
        dmp, amp, scale = sfanet(image_preprocessed)

    concat_outputs = concatenate([dmp, scale], name="concat_outputs")

    training_model = Model(inputs=inputs, outputs=[concat_outputs, amp], name='sfanet_train')
    testing_model  = Model(inputs=inputs, outputs=dmp,                 name='sfanet_test')
    return training_model, testing_model

