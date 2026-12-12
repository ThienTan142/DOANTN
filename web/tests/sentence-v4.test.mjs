import test from 'node:test';
import assert from 'node:assert/strict';
import {glossToVietnamese} from '../dist/static/sentence.mjs';

// Evidence: reviewed train text families. Neither targets nor sample IDs are used in production.
const supported=[
 [['Bạn','đọc','gì ?'],'Bạn đọc gì?','single-action-what-question-v4'],
 [['Bạn','muốn','gì?'],'Bạn muốn gì?','single-action-what-question-v4'],
 [['Anh','mua','gì ?'],'Anh mua gì?','single-action-what-question-v4'],
 [['Bạn','học','gì?'],'Bạn học gì?','single-action-what-question-v4'],
 [['Bạn','làm','gì?'],'Bạn làm gì?','single-action-what-question-v4'],
 [['chị','gì','nấu?'],'Chị nấu gì?','single-action-what-question-v4'],
 [['chúng','ta','chọn','gì?'],'Chúng ta chọn gì?','single-action-what-question-v4'],
 [['bà','tôi','xoài','ăn','thích'],'Bà tôi thích ăn xoài.','family-subject-clause-v4'],
 [['bố tôi','đá bóng','thích'],'Bố tôi thích đá bóng.','family-subject-clause-v4'],
 [['mẹ','tôi','món','Trung Hoa','vài','nấu'],'Mẹ tôi nấu vài món Trung Hoa.','family-subject-clause-v4'],
 [['bà tôi','mèo','thích'],'Bà tôi thích mèo.','family-subject-clause-v4'],
 [['mẹ','của','tôi','mèo','thích'],'Mẹ của tôi thích mèo.','family-subject-clause-v4'],
 [['bố','tôi','tách trà','một','uống','muốn.'],'Bố tôi muốn uống một tách trà.','family-subject-clause-v4'],
 [['mẹ tôi','ngành','Quan hệ cộng đồng','học.'],'Mẹ tôi học ngành Quan hệ cộng đồng.','family-subject-clause-v4'],
 [['bà tôi','không','đọc','sách'],'Bà tôi không đọc sách.','family-subject-clause-v4'],
 [['tôi','ở','bưu điện'],'Tôi ở bưu điện.','explicit-location-v4'],
 [['tôi','phòng 215','ở'],'Tôi ở phòng 215.','explicit-location-v4'],
 [['tôi','ở','phòng','12A'],'Tôi ở phòng 12A.','explicit-location-v4'],
 [['anh','phòng 204','ở?'],'Anh ở phòng 204?','explicit-location-v4'],
];
for(const [tokens,text,ruleId]of supported)test(`bounded v4: ${tokens.join('|')}`,()=>{
 const before=[...tokens],value=glossToVietnamese(tokens);assert.equal(value.text,text);assert.equal(value.ruleId,ruleId);assert.equal(value.method,'rule');assert.equal(value.requiresReview,false);assert.deepEqual(tokens,before);assert.deepEqual(value.sourceTokens,before);
});

for(const tokens of [
 ['Bạn','nha sĩ','đến.'],['Bạn','đến','muộn?'],['Bạn','sống','ở đâu?'],['tôi','đến','bây giờ.'],['tôi','đến','mấy giờ?'],
 ['tôi','ở','bây giờ'],['tôi','ở','mấy giờ?'],['tôi','ở','đâu?'],['tôi','ở','muộn?'],['tôi','ở','bưu điện','không?'],
 ['mẹ','bạn','mèo','thích.'],['bà','tôi','nghĩ','bạn','thích'],['bố tôi','biết','anh','đọc','thích'],
 ['bà tôi','rượu','uống','không'],['mẹ tôi','sách','một quyển','bút','hai chiếc','mua','muốn'],
 ['Bạn','không','muốn','gì?'],['Bạn','mua','thịt','gì?'],['Bạn','mua','gì','và','đọc','sách'],
 ['Bạn','đọc','đọc','gì?'],['Bạn','đọc.','gì?'],['Bạn','gì','<unk>'],['tôi','phòng','3','bưu điện','ở'],
 ['Tôi','làm','gì'],['bạn','muốn','gì'], // New WH family requires explicit source question punctuation.
])test(`v4 refuses unresolved scope: ${tokens.join('|')}`,()=>{
 const value=glossToVietnamese(tokens);assert.equal(value.method,'joined');assert.equal(value.requiresReview,true);assert.deepEqual(value.sourceTokens,tokens);
});

test('what-question rule cannot fabricate tense or modality missing from gloss',()=>{
 const value=glossToVietnamese(['Bạn','đọc','gì?']);assert.equal(value.text,'Bạn đọc gì?');assert.doesNotMatch(value.text,/đang|đã|vừa|có thể/u);
});
